import hashlib
import json
import logging
import os
import re
import sqlite3
import struct
import sys
import threading
import unicodedata
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Collection, Tuple
import numpy as np

logger = logging.getLogger(__name__)

_REQUEST_QUERY_VEC_CACHE: ContextVar[Optional[Dict[Tuple[str, str], List[float]]]] = ContextVar(
    "hybrid_searcher_query_vec_cache",
    default=None,
)

from backend.config import (
    DB_PATH, DEFAULT_TOP_K, FTS_WEIGHT, SEMANTIC_WEIGHT,
    RRF_K, DEFAULT_EMBED_MODEL
)
from backend.text_cleaner import normalize_vietnamese_text, sanitize_for_prompt_context
from backend.bilingual_terms import bilingual_equivalents_for, expand_bilingual_query_terms
from backend.ollama_client import OllamaClient
from backend.indexer import unpack_vector
from backend.topic_router import TopicRouter
from backend.lexical_search import (
    STOPWORDS,
    check_local_definition_and_catalog,
    clean_fts_query,
    extract_differential_operands,
    extract_document_scope_tokens,
    extract_query_concepts,
    is_heading_or_toc_chunk,
)
from backend.semantic_search import (
    cosine_similarity_unit,
    normalize_unit_vector,
    rrf_merge_scores,
)
from backend.source_freshness import (
    FreshnessResult,
    check_doc_freshness,
    freshness_request_scope,
    get_fresh_doc_ids,
)


class HybridSearcher:
    def __init__(
        self,
        db_path: Optional[Union[Path, str]] = None,
        src_dir: Optional[Path] = None,
        data_dir: Optional[Path] = None,
    ):
        self._db_path = Path(db_path) if db_path is not None else None
        self._src_dir = src_dir
        self._data_dir = data_dir
        self.ollama = OllamaClient()
        self.topic_router = TopicRouter(self._db_path)
        self.last_topic_routing: Optional[Dict[str, Any]] = None
        self._stale_sidecar_entry: Optional[tuple] = None
        self._vec_cache_lock = threading.Lock()
        self._semantic_matrix_cache: Optional[Dict[str, Any]] = None
        self._tree_searcher_lock = threading.Lock()
        self._tree_searcher_cache: Optional[Tuple[tuple, Any]] = None
        self._allow_semantic_matrix_cache = False
        self._scoped_chunk_ids_getter = None

    @property
    def db_path(self) -> Path:
        if self._db_path is not None:
            return self._db_path
        from backend.config import DB_PATH as CONFIG_DB_PATH
        return CONFIG_DB_PATH

    @db_path.setter
    def db_path(self, val: Optional[Union[Path, str]]):
        self._db_path = Path(val) if val is not None else None
        self._stale_sidecar_entry = None
        with self._vec_cache_lock:
            self._semantic_matrix_cache = None
        with self._tree_searcher_lock:
            self._tree_searcher_cache = None
        if hasattr(self, "topic_router"):
            self.topic_router.db_path = self._db_path

    @staticmethod
    def _path_stat_sig(path: Path) -> Optional[Tuple[int, int, int, int]]:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def _sidecar_staleness_sig(self, sidecar_path: Path) -> tuple:
        db_p = self.db_path
        return (
            str(db_p),
            str(sidecar_path),
            self._path_stat_sig(db_p),
            self._path_stat_sig(Path(f"{db_p}-wal")),
            self._path_stat_sig(Path(f"{db_p}-journal")),
            self._path_stat_sig(sidecar_path),
            self._path_stat_sig(Path(f"{sidecar_path}-wal")),
        )

    def plan_topic_routing(self, query: str, document_id: Optional[int] = None) -> Dict[str, Any]:
        with self._connection() as conn:
            return self.topic_router.plan_routing(
                query, conn=conn, db_path=self.db_path, document_id=document_id
            )

    def get_connection(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            from backend.indexer import KnowledgeIndexer
            KnowledgeIndexer(self.db_path)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def connect(self) -> sqlite3.Connection:
        return self.get_connection()

    @contextmanager
    def _connection(self):
        """Yield a SQLite connection whether get_connection() returns a Connection or context manager."""
        raw = self.get_connection()
        if isinstance(raw, sqlite3.Connection):
            with closing(raw) as conn:
                with conn:
                    yield conn
            return
        if hasattr(raw, "__enter__"):
            with raw as conn:
                yield conn
            return
        with closing(raw) as conn:
            yield conn

    @staticmethod
    def _clean_fts_query(query: str) -> str:
        """Sanitize query string for FTS5 syntax, avoiding syntax errors with special chars."""
        return clean_fts_query(query)

    def document_freshness(self, doc_id: int) -> Optional[FreshnessResult]:
        """Inspect freshness of doc_id against disk and watcher state; None if no documents table."""
        with self._connection() as conn:
            return check_doc_freshness(
                conn,
                doc_id,
                db_path=self.db_path,
                src_dir=self._src_dir,
                data_dir=self._data_dir,
            )

    def _fresh_doc_id_set(
        self,
        conn: sqlite3.Connection,
        candidate_doc_ids: Optional[Collection[int]] = None,
    ) -> Optional[set[int]]:
        ids = get_fresh_doc_ids(
            conn,
            db_path=self.db_path,
            src_dir=self._src_dir,
            data_dir=self._data_dir,
            candidate_doc_ids=candidate_doc_ids,
        )
        return set(ids) if ids is not None else None

    def _resolve_scope_ids(
        self,
        conn: sqlite3.Connection,
        document_id: Optional[int],
        document_ids: Optional[Collection[int]],
    ) -> tuple[Optional[int], Optional[list[int]], bool]:
        if document_id is not None:
            fresh_set = self._fresh_doc_id_set(conn, [document_id])
            if fresh_set is None:
                return document_id, None, False
            if int(document_id) not in fresh_set:
                return document_id, [], True
            return document_id, None, False
        if document_ids is not None:
            requested = [int(i) for i in document_ids]
            if not requested:
                return None, [], True
            fresh_set = self._fresh_doc_id_set(conn, requested)
            if fresh_set is None:
                return None, requested, False
            allowed = [i for i in requested if i in fresh_set]
            return None, allowed, len(allowed) == 0
        fresh_set = self._fresh_doc_id_set(conn, None)
        if fresh_set is None:
            return None, None, False
        allowed = sorted(fresh_set)
        return None, allowed, len(allowed) == 0

    def _filter_fresh_chunks(
        self,
        conn: sqlite3.Connection,
        chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        candidate_ids = {
            int(c["doc_id"])
            for c in chunks
            if not c.get("is_private") and not c.get("material_id") and c.get("doc_id") is not None
        }
        if not candidate_ids:
            return list(chunks)
        fresh_set = self._fresh_doc_id_set(conn, candidate_ids)
        if fresh_set is None:
            return list(chunks)
        return [
            c for c in chunks
            if c.get("is_private")
            or c.get("material_id")
            or (c.get("doc_id") is not None and int(c["doc_id"]) in fresh_set)
        ]

    def source_page_chunks(self, doc_id: int, page_num: int, limit: int = 12) -> List[Dict[str, Any]]:
        """Use the explicitly selected page; document titles are only labels."""
        with self._connection() as conn:
            freshness = check_doc_freshness(
                conn,
                doc_id,
                db_path=self.db_path,
                src_dir=self._src_dir,
                data_dir=self._data_dir,
            )
            if freshness is not None and not freshness.fresh:
                return []
            rows=conn.execute('''SELECT id AS chunk_id,doc_id,book_title,filename,page_num,chunk_index,text
                FROM chunks WHERE doc_id=? AND page_num=? ORDER BY chunk_index,id LIMIT ?''',
                (doc_id,page_num,limit)).fetchall()
        result=[]
        for row in rows:
            item=dict(row)
            if not item['text'].strip(): continue
            item['safe_text']=sanitize_for_prompt_context(item['text'])
            item['source_type']='selected_page'
            result.append(item)
        self._attach_page_quality_metadata(result)
        return result

    def score_page_chunks(
        self,
        chunks: List[Dict[str, Any]],
        query: str,
        doc_id: int,
        page_num: int,
        embed_model: Optional[str] = DEFAULT_EMBED_MODEL,
    ) -> None:
        """Score verified chunks on the selected page using stored vectors and embedding model.

        Fails closed on missing/zero/nonfinite/dimension-invalid vectors or embedding errors.
        Never borrows vectors or scores across documents, pages, or files.
        """
        if not chunks or not embed_model or not query:
            return

        use_native = False
        native_embed_models = {"bge-m3-mlx-fp16", "bge-m3-mlx", "native-bge"}
        if sys.platform != "darwin" and (embed_model in native_embed_models or "mlx" in (embed_model or "")):
            return

        installed_digest = None
        with self._connection() as conn:
            _, _, empty_scope = self._resolve_scope_ids(conn, doc_id, None)
            if empty_scope:
                return
            try:
                row = conn.execute("SELECT model_digest FROM corpus_vector_provenance WHERE full_text=1 LIMIT 1").fetchone()
                if row:
                    installed_digest = row[0]
            except sqlite3.Error:
                pass

        if installed_digest and installed_digest.startswith("ollama-sha256:"):
            use_native = False
        elif installed_digest and installed_digest.startswith("bge-m3-mlx-fp16@"):
            if sys.platform != "darwin":
                logger.warning("Installed native BGE knowledge pack requires macOS; dense retrieval disabled")
                return
            use_native = True
        elif os.getenv("EMBED_BACKEND") == "ollama":
            use_native = False
        elif os.getenv("EMBED_BACKEND") in ("native", "mlx"):
            if sys.platform != "darwin":
                logger.warning("Native embedding requires macOS; dense retrieval disabled")
                return
            use_native = True
        elif sys.platform == "darwin" and (embed_model is None or embed_model in native_embed_models or "mlx" in str(embed_model)):
            use_native = True
        else:
            use_native = False

        if use_native:
            from backend.native_embedding import NativeEmbeddingClient
            if not NativeEmbeddingClient.available():
                return

        from backend.native_embedding import BGE_NATIVE_IDENTITY
        try:
            expected_identity = BGE_NATIVE_IDENTITY if use_native else getattr(
                self.ollama, "embedding_identity", lambda model: None)(embed_model)
        except Exception as exc:
            logger.warning("Embedding identity unavailable; dense retrieval disabled: %s", type(exc).__name__)
            return
        if not expected_identity:
            return

        if use_native:
            from backend.native_embedding import NativeEmbeddingClient
            try:
                query_vec = NativeEmbeddingClient().get_embedding(query, expected_identity=expected_identity)
            except Exception as exc:
                logger.warning("Selected-page embedding unavailable: %s", type(exc).__name__)
                return
        else:
            embed_client = getattr(self, "ollama", None)
            if embed_client is None or not hasattr(embed_client, "get_embedding"):
                return
            try:
                from backend.gpu_lock import gpu_coordinator
                with gpu_coordinator.acquire_for_inference():
                    query_vec = embed_client.get_embedding(query, model=embed_model)
            except Exception:
                return

        if query_vec is None:
            return

        if not use_native:
            try:
                post_identity = getattr(self.ollama, "embedding_identity", lambda model: None)(embed_model)
            except Exception as exc:
                logger.warning("Post-query embedding identity check failed: %s", type(exc).__name__)
                return
            if post_identity != expected_identity:
                return
        try:
            q_arr = np.array(query_vec, dtype=np.float32)
        except Exception:
            return
        if q_arr.ndim != 1 or q_arr.size == 0 or not np.all(np.isfinite(q_arr)):
            return
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm <= 0 or not np.isfinite(q_norm):
            return
        q_arr = q_arr / q_norm

        target_chunks = [
            c for c in chunks
            if c.get("chunk_id") is not None
            and c.get("doc_id") == doc_id
            and c.get("page_num") == page_num
        ]
        if not target_chunks:
            return

        import hashlib
        chunk_ids = [c["chunk_id"] for c in target_chunks]
        id_to_row = {}
        try:
            with self._connection() as conn:
                placeholders = ",".join("?" for _ in chunk_ids)
                sql = f"""
                    SELECT c.id, c.doc_id, c.filename, c.page_num, c.chunk_index, c.text, c.embedding,
                           p.text_sha256, p.model_digest, p.vector_sha256, p.dimensions, p.full_text
                    FROM chunks c JOIN corpus_vector_provenance p ON p.chunk_id = c.id
                    WHERE c.id IN ({placeholders}) AND c.doc_id = ? AND c.page_num = ?
                      AND c.embedding IS NOT NULL AND p.model_digest = ? AND p.full_text = 1 AND p.dimensions = ?
                """  # nosec B608
                cursor = conn.execute(sql, (*chunk_ids, doc_id, page_num, expected_identity, len(q_arr)))
                for row in cursor.fetchall():
                    cid = row["id"] if isinstance(row, sqlite3.Row) else row[0]
                    id_to_row[cid] = row
        except Exception:
            return

        for c in target_chunks:
            row = id_to_row.get(c["chunk_id"])
            if not row:
                continue
            r_filename = row["filename"] if isinstance(row, sqlite3.Row) else row[2]
            r_chunk_index = row["chunk_index"] if isinstance(row, sqlite3.Row) else row[4]
            r_text = row["text"] if isinstance(row, sqlite3.Row) else row[5]
            blob = row["embedding"] if isinstance(row, sqlite3.Row) else row[6]

            if (
                c.get("filename") != r_filename
                or c.get("chunk_index") != r_chunk_index
                or c.get("text") != r_text
                or not blob
            ):
                continue

            actual_text_sha = hashlib.sha256(r_text.encode("utf-8")).hexdigest()
            actual_vec_sha = hashlib.sha256(blob).hexdigest()
            p_text_sha = row["text_sha256"] if isinstance(row, sqlite3.Row) else row[7]
            p_vec_sha = row["vector_sha256"] if isinstance(row, sqlite3.Row) else row[9]
            if actual_text_sha != p_text_sha or actual_vec_sha != p_vec_sha:
                continue

            try:
                doc_vec = unpack_vector(blob)
            except Exception:  # nosec B112
                continue
            if not isinstance(doc_vec, np.ndarray) or doc_vec.shape != q_arr.shape:
                continue
            if not np.all(np.isfinite(doc_vec)):
                continue
            d_norm = float(np.linalg.norm(doc_vec))
            if d_norm <= 0 or not np.isfinite(d_norm):
                continue
            if use_native and abs(d_norm - 1.0) > 1e-3:
                continue
            sim = float(np.dot(q_arr, doc_vec / d_norm))
            if np.isfinite(sim):
                c["semantic_score"] = sim


    def _attach_page_quality_metadata(self, items: List[Dict[str, Any]]) -> None:
        """Attach page quality and validation warnings if corpus_page_quality or document_source_quality exists."""
        if not items:
            return
        try:
            with self._connection() as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "corpus_page_quality" in tables:
                    for item in items:
                        if item.get("is_private") or item.get("material_id"):
                            continue
                        fn = item.get("filename")
                        pn = item.get("page_num")
                        if fn and pn is not None:
                            row = conn.execute(
                                "SELECT needs_review, warnings_json, review_path, raw_capture FROM corpus_page_quality WHERE filename=? AND page_num=?",
                                (fn, pn)
                            ).fetchone()
                            if row:
                                item["page_quality"] = {
                                    "needs_review": bool(row["needs_review"]),
                                    "warnings": json.loads(row["warnings_json"]) if row["warnings_json"] else [],
                                    "review_path": row["review_path"],
                                    "raw_capture": bool(row["raw_capture"]),
                                }
                elif "document_source_quality" in tables:
                    for item in items:
                        if item.get("is_private") or item.get("material_id"):
                            continue
                        fn = item.get("filename")
                        if fn:
                            row = conn.execute(
                                "SELECT pages_summary FROM document_source_quality WHERE filename=?",
                                (fn,)
                            ).fetchone()
                            if row and row["pages_summary"]:
                                item["page_quality"] = {
                                    "needs_review": False,
                                    "warnings": [],
                                    "pages_summary": json.loads(row["pages_summary"]),
                                }
        except Exception:  # nosec B110
            pass

    def expand_markdown_answers(self, chunks, max_chunks=12, max_chars=12000):
        """Bind an indexed Markdown exercise body to its adjacent numbered answer.

        Reading sections are not PDF pages. Expand only an exact stored anchor
        with the layout: numbered exercise heading, body, matching answer
        heading, answer body. Keep each added row independently citable.
        """
        added = []
        with self._connection() as conn:
            result = self._filter_fresh_chunks(conn, chunks)
            if not result:
                return []
            size = sum(len(c.get("text", "")) for c in result)
            seen = {c.get("chunk_id", c.get("id")) for c in result}
            positions = {c.get("chunk_id", c.get("id")): i for i, c in enumerate(result)}
            anchors_snapshot = list(result)
            for anchor in anchors_snapshot:
                if anchor.get("is_private") or anchor.get("material_id"):
                    continue
                if Path(str(anchor.get("filename", ""))).suffix.casefold() not in {".md", ".markdown"}:
                    continue
                cid = anchor.get("chunk_id", anchor.get("id"))
                row = conn.execute("SELECT id AS chunk_id,doc_id,book_title,filename,page_num,chunk_index,text FROM chunks WHERE id=?", (cid,)).fetchone()
                keys = ("doc_id", "filename", "page_num", "chunk_index", "text")
                if row is None or any(anchor.get(k) != row[k] for k in keys):
                    continue
                page = row["page_num"]
                nearby = conn.execute(
                    "SELECT id AS chunk_id,doc_id,book_title,filename,page_num,chunk_index,text FROM chunks "
                    "WHERE doc_id=? AND filename=? AND page_num BETWEEN ? AND ? ORDER BY page_num,chunk_index,id",
                    (row["doc_id"], row["filename"], page-1, page+2),
                ).fetchall()
                by_section = {}
                for item in nearby:
                    by_section.setdefault(item["page_num"], []).append(item)
                before = by_section.get(page-1, [])
                after = by_section.get(page+1, [])
                if len(before) != 1 or len(after) != 1:
                    continue
                question_heading = re.fullmatch(
                    r"(?i)\s*#{1,6}\s+(?:bài\s+tập|exercises?|problems?)\s+(\d+(?:[.:]\d+)*)[.:]?(?:[ \t]+[^\n]*)?\s*",
                    before[0]["text"],
                )
                answer_heading = re.fullmatch(
                    r"(?i)\s*#{1,6}\s+(?:đáp\s+án|lời\s+giải|answers?|solutions?)\s+"
                    r"(?:(?:bài|câu|exercise|problem)\s+)?(\d+(?:[.:]\d+)*)[.:]?[ \t]*",
                    after[0]["text"],
                )
                if not question_heading or not answer_heading or question_heading[1] != answer_heading[1]:
                    continue
                for item in by_section.get(page+2, []):
                    if (not item["text"].strip() or re.match(r"^\s*#{1,6}\s", item["text"])):
                        continue
                    if item["chunk_id"] in seen:
                        # Annotate only the verified stored answer; preserve
                        # caller-owned records and their citation positions.
                        pos = positions[item["chunk_id"]]
                        result[pos] = dict(result[pos], exercise_question=row["text"])
                        continue
                    if len(result) >= max_chunks or size+len(item["text"]) > max_chars:
                        break
                    candidate = dict(item)
                    candidate.update(safe_text=sanitize_for_prompt_context(item["text"]),
                                     citation_label=f"[{item['book_title']}, Đoạn {item['page_num']}]",
                                     source_type="exercise_answer_context", exercise_question=row["text"])
                    positions[item["chunk_id"]] = len(result)
                    result.append(candidate); added.append(candidate)
                    seen.add(item["chunk_id"]); size += len(item["text"])
        if added:
            self._attach_page_quality_metadata(added)
        return result

    def expand_page_context(
        self,
        chunks: List[Dict[str, Any]],
        max_chunks: int = 12,
        max_chars: int = 12000
    ) -> List[Dict[str, Any]]:
        """
        Bounded same-page neighboring context expansion.
        Keep all input anchors unchanged in their order, never mutate.
        Verify each anchor against DB identity (chunk_id/doc_id/filename/page/chunk_index/text);
        only retrieve immediate +/-1 chunk_index with SAME doc_id, filename AND page_num.
        Append whole distinct neighbor rows as separately citable records with safe_text,
        normal citation_label, quality metadata, source_type neighboring_context.
        Do not fabricate semantic/hybrid scores on neighbors.
        Bounded total count/chars: preserve anchors even if over budget, but then add none.
        Missing/mismatched identities cannot expand.
        """
        if not chunks:
            return []

        result = list(chunks)
        try:
            with self._connection() as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "chunks" not in tables:
                    return result

                result = self._filter_fresh_chunks(conn, result)
                if not result:
                    return []
                total_chunks = len(result)
                total_chars = sum(len(c.get("text", "")) for c in result)
                if total_chunks >= max_chunks or total_chars >= max_chars:
                    return result

                seen_ids = set()
                seen_keys = set()
                for c in result:
                    cid = c.get("chunk_id") if c.get("chunk_id") is not None else c.get("id")
                    if cid is not None:
                        seen_ids.add(cid)
                    seen_keys.add((c.get("doc_id"), c.get("filename"), c.get("page_num"), c.get("chunk_index")))

                new_neighbors = []
                for c in list(result):
                    if c.get("is_private") or c.get("material_id"):
                        continue
                    cid = c.get("chunk_id") if c.get("chunk_id") is not None else c.get("id")
                    doc_id = c.get("doc_id")
                    filename = c.get("filename")
                    page_num = c.get("page_num") if c.get("page_num") is not None else c.get("page")
                    chunk_index = c.get("chunk_index")
                    text = c.get("text")

                    if any(v is None for v in (cid, doc_id, filename, page_num, chunk_index, text)):
                        continue

                    row = conn.execute(
                        "SELECT id AS chunk_id, doc_id, book_title, filename, page_num, chunk_index, text FROM chunks WHERE id = ?",
                        (cid,)
                    ).fetchone()
                    if not row:
                        continue
                    if not (row["doc_id"] == doc_id and row["filename"] == filename and
                            row["page_num"] == page_num and row["chunk_index"] == chunk_index and
                            row["text"] == text):
                        continue

                    # Verified anchor identity. Query immediate +/-1 chunk_index on same doc, filename, page
                    candidates = conn.execute(
                        """SELECT id AS chunk_id, doc_id, book_title, filename, page_num, chunk_index, text
                           FROM chunks
                           WHERE doc_id = ? AND filename = ? AND page_num = ? AND chunk_index IN (?, ?)
                           ORDER BY chunk_index""",
                        (doc_id, filename, page_num, chunk_index - 1, chunk_index + 1)
                    ).fetchall()

                    for cand_row in candidates:
                        cand = dict(cand_row)
                        cand_id = cand["chunk_id"]
                        cand_key = (cand["doc_id"], cand["filename"], cand["page_num"], cand["chunk_index"])
                        if cand_id in seen_ids or cand_key in seen_keys:
                            continue
                        if not cand["text"].strip():
                            continue
                        cand_len = len(cand["text"])
                        if total_chunks + 1 > max_chunks or total_chars + cand_len > max_chars:
                            continue

                        cand["safe_text"] = sanitize_for_prompt_context(cand["text"])
                        fname_lower = str(cand.get("filename", "")).lower()
                        if fname_lower.endswith((".docx", ".txt", ".md", ".markdown")):
                            unit = "Đoạn"
                        elif fname_lower.endswith((".png", ".jpg", ".jpeg")):
                            unit = "Hình"
                        else:
                            unit = "Trang"
                        cand["citation_label"] = f"[{cand['book_title']}, {unit} {cand['page_num']}]"
                        cand["source_type"] = "neighboring_context"

                        seen_ids.add(cand_id)
                        seen_keys.add(cand_key)
                        total_chunks += 1
                        total_chars += cand_len
                        new_neighbors.append(cand)

                if new_neighbors:
                    self._attach_page_quality_metadata(new_neighbors)
                    result.extend(new_neighbors)
        except Exception:
            return result

        return result

    @staticmethod
    def _number_phrases(query: str) -> str:
        """Keep named concepts such as 'Hệ thống 1' together in FTS, including ellipsis like 'Hệ thống 1 vs 2'."""
        words = re.findall(r"\w+", query, re.UNICODE)
        phrases = []
        m_ellipsis = re.search(r'([^\d\W]+(?:\s+[^\d\W]+)*)\s+(\d+)\s*(?:vs\.?|và|với|hoặc|-)\s*(\d+)', query, re.UNICODE)
        if m_ellipsis:
            base = m_ellipsis.group(1).strip()
            phrases.append(f"{base} {m_ellipsis.group(2).strip()}")
            phrases.append(f"{base} {m_ellipsis.group(3).strip()}")
        for index, word in enumerate(words):
            if not word.isdigit() or index < 2:
                continue
            prefix = words[index - 2:index]
            if all(part.isalpha() for part in prefix):
                phrase = " ".join((*prefix, word))
                if phrase not in phrases:
                    phrases.append(phrase)
        return " OR ".join('"' + phrase + '"' for phrase in phrases)

    def named_pdf(self, query: str) -> Optional[Tuple[int, str]]:
        """Resolve one explicitly named library PDF before topic routing.

        Prefer the longest matching name for overlapping basenames. Never
        choose between duplicates or override a caller's explicit scope.
        """
        normalized = unicodedata.normalize("NFC", query).casefold()
        if len(re.findall(r"\.pdf\b", normalized)) != 1:
            return None
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT id, filename FROM documents").fetchall()
        matches = []
        for did, filename in rows:
            name = unicodedata.normalize("NFC", Path(filename).name).casefold()
            if name.endswith(".pdf") and re.search(r"(?<![\w.-])" + re.escape(name) + r"\b", normalized):
                matches.append((did, name))
        longest = max((len(name) for _, name in matches), default=0)
        exact = [pair for pair in matches if len(pair[1]) == longest]
        return exact[0] if len(exact) == 1 else None

    def search_fts(
        self,
        query: str,
        limit: int = 20,
        document_id: Optional[int] = None,
        document_ids: Optional[Collection[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Perform Full-Text BM25 Search using SQLite FTS5 with heading demotion and document scope."""
        if document_id is None and document_ids is None:
            named = self.named_pdf(query)
            if named:
                document_id = named[0]
        clean_raw_fts = self._clean_fts_query(query)
        if not clean_raw_fts:
            return []
        bilingual_phrases = expand_bilingual_query_terms(query, max_terms=4)
        bilingual_fts_terms: list[str] = []
        seen_bp_fts: set[str] = set()
        for bp in bilingual_phrases:
            clean_bp = re.sub(r'["\'\*\^\:\(\)\[\]\{\}\+\-\~]', ' ', bp).strip()
            if not clean_bp:
                continue
            for norm_bp in (unicodedata.normalize("NFC", clean_bp), unicodedata.normalize("NFD", clean_bp)):
                if norm_bp and norm_bp not in seen_bp_fts:
                    seen_bp_fts.add(norm_bp)
                    bilingual_fts_terms.append(f'"{norm_bp}"')
        if bilingual_fts_terms:
            fts_query = f"text : ({clean_raw_fts} OR {' OR '.join(bilingual_fts_terms)})"
        else:
            fts_query = f"text : ({clean_raw_fts})"

        q_lower = query.lower()
        is_definition_q = any(k in q_lower for k in (
            "là gì", "định nghĩa", "khái niệm", "tính chất", "điều kiện", "nguyên lý",
            "thế nào", "đặc điểm", "công thức", "lý thuyết", "học thuyết", "bản chất", "ý nghĩa",
            "what is", "what are", "define", "definition", "meaning of",
        ))
        scope_tokens = extract_document_scope_tokens(query)
        concept_phrases = extract_query_concepts(query)
        effective_concepts = list(dict.fromkeys([*concept_phrases, *bilingual_phrases]))
        diff_operands = extract_differential_operands(query)
        diff_fts_phrases = []
        for v_num, v_den, ord_val, coef in diff_operands:
            if ord_val >= 2:
                diff_fts_phrases.extend([
                    f'\"d {ord_val}{v_num} d{v_den} {ord_val}\"',
                    f'\"d {ord_val}{v_num} d {v_den} {ord_val}\"',
                    f'\"d {ord_val} {v_num} d{v_den} {ord_val}\"',
                    f'\"d {ord_val} {v_num} d {v_den} {ord_val}\"',
                    f'\"{ord_val}{v_num}\"',
                    f'\"d^{ord_val}{v_num} d{v_den}^{ord_val}\"',
                    f'\"d^{ord_val}{v_num} d {v_den}^{ord_val}\"',
                ])
                if ord_val == 2:
                    diff_fts_phrases.extend([
                        f'\"d²{v_num} d{v_den}²\"',
                        f'\"d²{v_num} d {v_den}²\"',
                        f'\"d² {v_num} d{v_den}²\"',
                        f'\"d² {v_num} d {v_den}²\"',
                    ])
                elif ord_val == 3:
                    diff_fts_phrases.extend([
                        f'\"d³{v_num} d{v_den}³\"',
                        f'\"d³{v_num} d {v_den}³\"',
                        f'\"d³ {v_num} d{v_den}³\"',
                        f'\"d³ {v_num} d {v_den}³\"',
                    ])
            else:
                diff_fts_phrases.extend([
                    f'\"d {v_num} d {v_den}\"',
                    f'\"d {v_num} d{v_den}\"',
                    f'\"d {v_num} {v_den}\"',
                    f'\"d{v_num} d {v_den}\"',
                    f'\"d{v_num} d{v_den}\"',
                    f'\"d{v_num} {v_den}\"',
                ])

        fetch_limit = max(limit * 4, 100)
        results = []
        try:
            with self._connection() as conn:
                eff_doc_id, eff_doc_ids, empty_scope = self._resolve_scope_ids(conn, document_id, document_ids)
                if empty_scope:
                    return []

                phrase_rows = []

                if eff_doc_id is not None:
                    doc_filter = "AND (? IS NULL OR c.doc_id = ?)"
                    doc_params = [eff_doc_id, eff_doc_id]
                elif eff_doc_ids is not None:
                    id_list = list(eff_doc_ids)
                    if id_list:
                        doc_filter = f"AND c.doc_id IN ({','.join('?' for _ in id_list)})"
                        doc_params = id_list
                    else:
                        doc_filter = "AND 0"
                        doc_params = []
                else:
                    doc_filter = "AND (? IS NULL OR c.doc_id = ?)"
                    doc_params = [None, None]

                # 0. Differential operand phrase queries with source whitespace variants
                if diff_fts_phrases:
                    unique_diff = list(dict.fromkeys(diff_fts_phrases))
                    or_diff_query = " OR ".join(unique_diff)
                    try:
                        d_rows = conn.execute(f"""
                            SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num,
                                   c.chunk_index, c.text, bm25(chunks_fts) as rank_score
                            FROM chunks_fts f JOIN chunks c ON f.rowid = c.id
                            WHERE chunks_fts MATCH ? {doc_filter}
                            ORDER BY rank_score ASC LIMIT ?
                        """, (f"text : ({or_diff_query})", *doc_params, fetch_limit)).fetchall()  # nosec B608
                        phrase_rows.extend(d_rows)
                    except Exception:  # nosec B110
                        pass

                # 1. Prioritized exact phrase queries for extracted concepts & bilingual equivalents
                for cp in effective_concepts:
                    clean_cp = re.sub(r'["\'\*\^\:\(\)\[\]\{\}\+\-\~]', ' ', cp).strip()
                    if clean_cp:
                        variants = (
                            (unicodedata.normalize("NFC", clean_cp), unicodedata.normalize("NFD", clean_cp))
                            if any(ord(ch) > 127 for ch in clean_cp)
                            else (clean_cp,)
                        )
                        for var_cp in dict.fromkeys(variants):
                            try:
                                p_rows = conn.execute(f"""
                                    SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num,
                                           c.chunk_index, c.text, bm25(chunks_fts) as rank_score
                                    FROM chunks_fts f JOIN chunks c ON f.rowid = c.id
                                    WHERE chunks_fts MATCH ? {doc_filter}
                                    ORDER BY rank_score ASC LIMIT ?
                                """, (f'text : ("{var_cp}")', *doc_params, fetch_limit)).fetchall()  # nosec B608
                                phrase_rows.extend(p_rows)
                            except Exception:  # nosec B110
                                pass

                # 2. Ordered/conjunctive AND queries for multi-word concepts
                for cp in concept_phrases:
                    clean_cp = re.sub(r'["\'\*\^\:\(\)\[\]\{\}\+\-\~]', ' ', cp).strip()
                    cp_words = [w for w in re.findall(r"\w+", clean_cp.lower()) if w not in STOPWORDS]
                    if len(cp_words) >= 2:
                        and_clause = " AND ".join(f'"{w}"*' for w in cp_words)
                        try:
                            a_rows = conn.execute(f"""
                                SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num,
                                       c.chunk_index, c.text, bm25(chunks_fts) as rank_score
                                FROM chunks_fts f JOIN chunks c ON f.rowid = c.id
                                WHERE chunks_fts MATCH ? {doc_filter}
                                ORDER BY rank_score ASC LIMIT ?
                            """, (f"text : ({and_clause})", *doc_params, fetch_limit)).fetchall()  # nosec B608
                            phrase_rows.extend(a_rows)
                        except Exception:  # nosec B110
                            pass

                # 3. Number phrases
                phrase_query = self._number_phrases(query)
                if phrase_query:
                    try:
                        n_rows = conn.execute(f"""
                            SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num,
                                   c.chunk_index, c.text, bm25(chunks_fts) as rank_score
                            FROM chunks_fts f JOIN chunks c ON f.rowid = c.id
                            WHERE chunks_fts MATCH ? {doc_filter}
                            ORDER BY rank_score ASC LIMIT ?
                        """, (f"text : ({phrase_query})", *doc_params, fetch_limit)).fetchall()  # nosec B608
                        phrase_rows.extend(n_rows)
                    except Exception:  # nosec B110
                        pass

                # 3.5 Distinctive named technical identifiers / acronyms (e.g. IFS, L-System, Write-Back, Fractal)
                ident_tokens = re.findall(
                    r"\b(?:[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Z]{2,}[A-Za-z0-9]*|[A-Z]\d{2,8})\b",
                    query,
                )
                ident_clauses = []
                for ident in dict.fromkeys(ident_tokens):
                    if "-" in ident:
                        parts = [p for p in ident.split("-") if p]
                        if parts:
                            ident_clauses.append("(" + " AND ".join(f'"{p}"' for p in parts) + ")")
                    elif len(ident) >= 2:
                        ident_clauses.append(f'"{ident}"')
                if ident_clauses:
                    clauses_to_run = ident_clauses if len(ident_clauses) <= 4 else [" OR ".join(ident_clauses)]
                    per_clause_limit = max(fetch_limit // len(clauses_to_run), 25)
                    for clause in clauses_to_run:
                        try:
                            i_rows = conn.execute(f"""
                                SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num,
                                       c.chunk_index, c.text, bm25(chunks_fts) as rank_score
                                FROM chunks_fts f JOIN chunks c ON f.rowid = c.id
                                WHERE chunks_fts MATCH ? {doc_filter}
                                ORDER BY rank_score ASC LIMIT ?
                            """, (f"text : ({clause})", *doc_params, per_clause_limit)).fetchall()  # nosec B608
                            phrase_rows.extend(i_rows)
                        except Exception:  # nosec B110
                            pass

                # 4. Broader OR terms query
                cursor = conn.execute(f"""
                    SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num, c.chunk_index, c.text,
                           bm25(chunks_fts) as rank_score
                    FROM chunks_fts f
                    JOIN chunks c ON f.rowid = c.id
                    WHERE chunks_fts MATCH ? {doc_filter}
                    ORDER BY rank_score ASC
                    LIMIT ?
                """, (fts_query, *doc_params, fetch_limit))  # nosec B608

                rows = phrase_rows + cursor.fetchall()
                unique_idents = list(dict.fromkeys(ident_tokens))
                doc_ident_sets: dict[int, set[str]] = {}
                if unique_idents:
                    for r in rows:
                        r_txt = r["text"]
                        did = r["doc_id"]
                        hits = doc_ident_sets.setdefault(did, set())
                        for ident in unique_idents:
                            if ident in hits:
                                continue
                            if re.search(rf"\b{re.escape(ident)}\b", r_txt, re.I) or (
                                "-" in ident and re.search(rf"\b{re.escape(ident.replace('-', ' '))}\b", r_txt, re.I)
                            ):
                                hits.add(ident)
                seen = set()
                scored_candidates = []
                for r in rows:
                    if r["id"] in seen:
                        continue
                    seen.add(r["id"])
                    raw_score = abs(float(r["rank_score"])) if r["rank_score"] else 0.0
                    # SQLite BM25 is negative: greater magnitude is a better match.
                    relevance = 10.0 * raw_score / (1.0 + raw_score)

                    # Prioritize named document scope using exact ASCII-folded tokens (Đ/đ -> d/D before NFD)
                    if scope_tokens:
                        def _fold_scope(s: str) -> str:
                            s = (s or "").replace("đ", "d").replace("Đ", "D")
                            return unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode("ascii").lower()
                        fn_ascii = _fold_scope(f"{r['filename']} {r['book_title'] or ''}")
                        fn_words = set(re.findall(r"[a-z0-9]+", fn_ascii))
                        scope_ascii = [tok for tok in (_fold_scope(t) for t in scope_tokens) if len(tok) >= 2]
                        if scope_ascii:
                            matches = sum(
                                1 for tok in scope_ascii
                                if tok in fn_words or (len(tok) >= 5 and tok in fn_ascii)
                            )
                            if matches > 0:
                                relevance += (matches / len(scope_ascii)) * 30.0

                    txt = r["text"]
                    txt_lower = txt.lower()
                    if unique_idents:
                        matched_idents = 0
                        for ident in unique_idents:
                            if re.search(rf"\b{re.escape(ident)}\b", txt, re.I) or (
                                "-" in ident and re.search(rf"\b{re.escape(ident.replace('-', ' '))}\b", txt, re.I)
                            ):
                                matched_idents += 1
                        if matched_idents:
                            relevance += matched_idents * 14.0
                        doc_cov = len(doc_ident_sets.get(r["doc_id"], ()))
                        if doc_cov >= 2:
                            relevance += doc_cov * 12.0
                    txt_norm = re.sub(r"xạtuyến", "xạ tuyến", txt_lower)

                    locally_attached, has_explanation, is_cat = check_local_definition_and_catalog(txt, effective_concepts)

                    # Demote TOC chunks across all queries heavily
                    if is_heading_or_toc_chunk(txt):
                        relevance -= 50.0

                    # Demote pure catalogue/playlist/syllabus chunks that do not explain the concept
                    if is_cat and not locally_attached:
                        relevance -= 35.0

                    if diff_operands:
                        txt_no_q = txt.replace(query, "")
                        cand_operands_outside = extract_differential_operands(txt_no_q)
                        matched_operands = [
                            q_op for q_op in diff_operands
                            if any(
                                c_op[0] == q_op[0]
                                and c_op[1] == q_op[1]
                                and c_op[2] == q_op[2]
                                and c_op[3] == q_op[3]
                                for c_op in cand_operands_outside
                            )
                        ]
                        if matched_operands:
                            relevance += 35.0
                            has_math_rel = bool(re.search(
                                r"(?:[><=≠≤≥]|tăng|giảm|dương|âm|đổi\s+dấu|kết\s+luận)",
                                txt_no_q,
                                re.I,
                            ))
                            if has_math_rel:
                                relevance += 15.0
                        else:
                            all_cand = extract_differential_operands(txt)
                            has_mismatching = any(
                                any(
                                    c_op[0].upper() == q_op[0].upper()
                                    and c_op[1].lower() == q_op[1].lower()
                                    and (c_op[0] != q_op[0] or c_op[1] != q_op[1] or c_op[2] != q_op[2] or c_op[3] != q_op[3])
                                    for c_op in all_cand
                                )
                                for q_op in diff_operands
                            )
                            if has_mismatching:
                                relevance -= 20.0
                            elif any(
                                any(
                                    c_op[0] == q_op[0]
                                    and c_op[1] == q_op[1]
                                    and c_op[2] == q_op[2]
                                    and c_op[3] == q_op[3]
                                    for c_op in all_cand
                                )
                                for q_op in diff_operands
                            ):
                                relevance -= 20.0

                    # Concept-tied scoring: prioritize exact concept hits and ordered/conjunctive candidates
                    has_exact_concept = any(cp.lower() in txt_lower for cp in effective_concepts)

                    if len(concept_phrases) >= 2:
                        matched_concepts = sum(
                            1
                            for cp in concept_phrases
                            if cp.lower() in txt_lower
                            or any(eq.lower() in txt_lower for eq in bilingual_equivalents_for(cp))
                        )
                        if matched_concepts >= 2:
                            relevance += 25.0
                        elif matched_concepts == 1:
                            relevance += 12.0
                    elif has_exact_concept:
                        relevance += 25.0

                    if not has_exact_concept and effective_concepts:
                        for cp in effective_concepts:
                            cp_words = [w for w in re.findall(r"\w+", cp.lower()) if w not in STOPWORDS]
                            if len(cp_words) >= 2 and all(w in txt_lower for w in cp_words):
                                relevance += 10.0
                                break

                    # Tie definition/support directly to locally attached explanation of the requested concept
                    if locally_attached:
                        if is_definition_q:
                            relevance += 25.0
                        else:
                            relevance += 15.0
                        if has_explanation:
                            relevance += 15.0
                    elif has_exact_concept and not is_cat:
                        # Chunk has concept and is body text, but definition cue is not strongly structured
                        if is_definition_q:
                            if any(d in txt_lower for d in ("định nghĩa", "khái niệm", "được định nghĩa là", "là giới hạn", "công thức", "definition")):
                                relevance += 8.0
                            if any(p in txt_norm for p in ("hai điều kiện", "tính chất", "thỏa", "f(u + v)", "f(αu)", "nguyên lý", "đặc điểm")):
                                relevance += 5.0

                    scored_candidates.append((relevance, r))

                # A named example is a stronger anchor than a generic
                # translated term shared by many chapters.
                example_labels = {
                    token for token in unique_idents
                    if re.fullmatch(r"[A-Z]{1,8}\d{2,8}", token)
                }
                if len(example_labels) == 1 and re.search(r"\b(?:example|ví dụ)\b|^\s*\w+\s*:", query, re.I):
                    label = re.compile(r"\b" + re.escape(next(iter(example_labels))) + r"\b", re.I)
                    scored_candidates.sort(
                        key=lambda pair: (bool(label.search(pair[1]["text"])), pair[0]), reverse=True
                    )
                else:
                    scored_candidates.sort(key=lambda x: x[0], reverse=True)
                for rank_idx, (rel, r) in enumerate(scored_candidates[:limit]):
                    results.append({
                        "chunk_id": r["id"],
                        "doc_id": r["doc_id"],
                        "book_title": r["book_title"],
                        "filename": r["filename"],
                        "page_num": r["page_num"],
                        "chunk_index": r["chunk_index"],
                        "text": r["text"],
                        "fts_rank": rank_idx + 1,
                        "fts_score": round(rel, 4),
                        "source_type": "fts"
                    })
        except Exception:
            # Fallback to LIKE query if FTS syntax fails
            try:
                with self._connection() as conn:
                    words = [w for w in query.split() if len(w) > 2]
                    if words:
                        conditions = " OR ".join(["c.text LIKE ?" for _ in words])
                        params = [f"%{w}%" for w in words]
                        if document_id is not None:
                            conditions = f"({conditions}) AND c.doc_id = ?"
                            params.append(document_id)
                        params.append(limit)
                        cursor = conn.execute(f"""
                            SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num, c.chunk_index, c.text
                            FROM chunks c
                            WHERE {conditions}
                            LIMIT ?
                        """, params)  # nosec B608
                        for rank_idx, r in enumerate(cursor.fetchall()):
                            results.append({
                                "chunk_id": r["id"],
                                "doc_id": r["doc_id"],
                                "book_title": r["book_title"],
                                "filename": r["filename"],
                                "page_num": r["page_num"],
                                "chunk_index": r["chunk_index"],
                                "text": r["text"],
                                "fts_rank": rank_idx + 1,
                                "fts_score": 1.0 / (rank_idx + 1),
                                "source_type": "like"
                            })
            except Exception:  # nosec B110
                pass

        return results

    def search_semantic(
        self,
        query: str,
        embed_model: str = DEFAULT_EMBED_MODEL,
        limit: int = 20,
        document_id: Optional[int] = None,
        document_ids: Optional[Collection[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Perform semantic vector search using cosine similarity over embeddings."""
        use_native = False
        native_embed_models = {"bge-m3-mlx-fp16", "bge-m3-mlx", "native-bge"}
        if sys.platform != "darwin" and (embed_model in native_embed_models or "mlx" in (embed_model or "")):
            return []

        installed_digest = None
        with self._connection() as conn:
            eff_doc_id, eff_doc_ids, empty_scope = self._resolve_scope_ids(conn, document_id, document_ids)
            if empty_scope:
                return []
            try:
                row = conn.execute("SELECT model_digest FROM corpus_vector_provenance WHERE full_text=1 LIMIT 1").fetchone()
                if row:
                    installed_digest = row[0]
            except sqlite3.Error:
                pass

        if installed_digest and installed_digest.startswith("ollama-sha256:"):
            use_native = False
        elif installed_digest and installed_digest.startswith("bge-m3-mlx-fp16@"):
            if sys.platform != "darwin":
                logger.warning("Installed native BGE knowledge pack requires macOS; dense retrieval disabled")
                return []
            use_native = True
        elif os.getenv("EMBED_BACKEND") == "ollama":
            use_native = False
        elif os.getenv("EMBED_BACKEND") in ("native", "mlx"):
            if sys.platform != "darwin":
                logger.warning("Native embedding requires macOS; dense retrieval disabled")
                return []
            use_native = True
        elif sys.platform == "darwin" and (embed_model is None or embed_model in native_embed_models or "mlx" in str(embed_model)):
            use_native = True
        else:
            use_native = False

        if use_native:
            from backend.native_embedding import NativeEmbeddingClient
            if not NativeEmbeddingClient.available():
                return []

        from backend.native_embedding import BGE_NATIVE_IDENTITY
        try:
            expected_identity = BGE_NATIVE_IDENTITY if use_native else getattr(
                self.ollama, "embedding_identity", lambda model: None)(embed_model)
        except Exception as exc:
            logger.warning("Embedding identity unavailable; dense retrieval disabled: %s", type(exc).__name__)
            return []
        if not expected_identity:
            return []

        with self._connection() as conn:
            try:
                compatible = conn.execute("""
                    SELECT 1 FROM chunks c JOIN corpus_vector_provenance p ON p.chunk_id=c.id
                    WHERE c.embedding IS NOT NULL AND p.model_digest=? AND p.full_text=1 LIMIT 1
                """, (expected_identity,)).fetchone()
            except sqlite3.Error:
                compatible = None
            if not compatible:
                return []

        cached_qvec = None
        cache_map = _REQUEST_QUERY_VEC_CACHE.get()
        try:
            cached_qvec = cache_map.get((query, str(expected_identity))) if cache_map is not None else None
            if cached_qvec is not None:
                query_vec = cached_qvec
            elif use_native:
                from backend.native_embedding import NativeEmbeddingClient
                query_vec = NativeEmbeddingClient().get_embedding(query, expected_identity=expected_identity)
                if query_vec is not None and cache_map is not None:
                    cache_map[(query, str(expected_identity))] = list(query_vec)
            else:
                from backend.gpu_lock import gpu_coordinator
                with gpu_coordinator.acquire_for_inference():
                    query_vec = self.ollama.get_embedding(query, model=embed_model)
        except Exception as exc:
            logger.warning("Query embedding unavailable; using keyword retrieval: %s", type(exc).__name__)
            return []
        if query_vec is None:
            return []

        if not use_native and cached_qvec is None:
            try:
                post_identity = getattr(self.ollama, "embedding_identity", lambda model: None)(embed_model)
            except Exception as exc:
                logger.warning("Post-query embedding identity check failed: %s", type(exc).__name__)
                return []
            if post_identity != expected_identity:
                return []
            if cache_map is not None:
                cache_map[(query, str(expected_identity))] = list(query_vec)

        q_arr = np.array(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q_arr)
        if q_norm == 0 or not np.all(np.isfinite(q_arr)):
            return []
        q_arr = (q_arr / q_norm).astype(np.float32, copy=False)
        if limit <= 0:
            return []

        min_sim = 0.50 if use_native else 0.45
        dim = int(len(q_arr))
        with self._connection() as conn:
            sig = self._semantic_matrix_sig(conn, expected_identity, dim, use_native)
            if sig is not None:
                vec_index = self._get_or_build_semantic_matrix(conn, sig, expected_identity, dim, use_native)
                chunk_ids = vec_index["chunk_ids"]
                doc_ids = vec_index["doc_ids"]
                matrix = vec_index["matrix"]
                if matrix.shape[0] == 0:
                    return []
                if eff_doc_id is not None:
                    mask = doc_ids == int(eff_doc_id)
                elif eff_doc_ids is not None:
                    id_arr = np.fromiter((int(i) for i in eff_doc_ids), dtype=np.int64)
                    if id_arr.size == 0:
                        return []
                    mask = np.isin(doc_ids, id_arr)
                else:
                    mask = np.ones(len(chunk_ids), dtype=bool)
                scoped_getter = getattr(self, "_scoped_chunk_ids_getter", None)
                if callable(scoped_getter):
                    scoped_ids = scoped_getter()
                    if scoped_ids is not None:
                        if not scoped_ids:
                            return []
                        scoped_arr = np.fromiter((int(cid) for cid in scoped_ids), dtype=np.int64)
                        mask = mask & np.isin(chunk_ids, scoped_arr)
                sub_matrix = matrix[mask]
                sub_cids = chunk_ids[mask]
                if sub_matrix.shape[0] == 0:
                    return []
                sims = sub_matrix @ q_arr
                valid_idx = np.flatnonzero(sims >= min_sim)
                if valid_idx.size == 0:
                    return []
                order = valid_idx[np.argsort(-sims[valid_idx], kind="mergesort")[:limit]]
                top_pairs = [(int(sub_cids[idx]), float(sims[idx])) for idx in order]
                placeholders = ",".join("?" for _ in top_pairs)
                meta_rows = conn.execute(
                    f"SELECT id, doc_id, book_title, filename, page_num, chunk_index, text FROM chunks WHERE id IN ({placeholders})",  # nosec B608
                    [cid for cid, _ in top_pairs],
                ).fetchall()
                by_id = {int(r["id"]): r for r in meta_rows}
                results = []
                for rank_idx, (cid, sim) in enumerate(top_pairs):
                    r = by_id.get(cid)
                    if r is None:
                        continue
                    results.append({
                        "chunk_id": r["id"],
                        "doc_id": r["doc_id"],
                        "book_title": r["book_title"],
                        "filename": r["filename"],
                        "page_num": r["page_num"],
                        "chunk_index": r["chunk_index"],
                        "text": r["text"],
                        "semantic_rank": rank_idx + 1,
                        "semantic_score": sim,
                        "source_type": "semantic",
                    })
                return results

            # Fallback when get_connection is mocked or DB is in-memory: run scoped SQL + vectorized scoring.
            sql = """
                SELECT c.id, c.doc_id, c.book_title, c.filename, c.page_num, c.chunk_index, c.text, c.embedding,
                       p.text_sha256, p.model_digest, p.vector_sha256, p.dimensions, p.full_text
                FROM chunks c JOIN corpus_vector_provenance p ON p.chunk_id = c.id
                WHERE c.embedding IS NOT NULL AND p.model_digest = ? AND p.full_text = 1 AND p.dimensions = ?
            """
            params: List[Any] = [expected_identity, dim]
            if eff_doc_id is not None:
                sql += " AND c.doc_id = ?"
                params.append(eff_doc_id)
            elif eff_doc_ids is not None:
                id_list = list(eff_doc_ids)
                if id_list:
                    sql += f" AND c.doc_id IN ({','.join('?' for _ in id_list)})"
                    params.extend(id_list)
                else:
                    sql += " AND 0"
            rows = conn.execute(sql, params).fetchall()
            valid_rows, norm_matrix = self._validate_semantic_rows(rows, expected_identity, dim, use_native)
            if norm_matrix.shape[0] == 0:
                return []
            sims = norm_matrix @ q_arr
            valid_idx = np.flatnonzero(sims >= min_sim)
            if valid_idx.size == 0:
                return []
            order = valid_idx[np.argsort(-sims[valid_idx], kind="mergesort")[:limit]]
            results = []
            for rank_idx, idx in enumerate(order):
                r = valid_rows[int(idx)]
                results.append({
                    "chunk_id": r["id"],
                    "doc_id": r["doc_id"],
                    "book_title": r["book_title"],
                    "filename": r["filename"],
                    "page_num": r["page_num"],
                    "chunk_index": r["chunk_index"],
                    "text": r["text"],
                    "semantic_rank": rank_idx + 1,
                    "semantic_score": float(sims[int(idx)]),
                    "source_type": "semantic",
                })
            return results

    def _semantic_matrix_sig(
        self,
        conn: sqlite3.Connection,
        expected_identity: str,
        dim: int,
        use_native: bool,
    ) -> Optional[tuple]:
        if not getattr(self, "_allow_semantic_matrix_cache", False) and (
            type(self).get_connection is not HybridSearcher.get_connection
            or "get_connection" in self.__dict__
        ):
            return None
        db_p = self.db_path
        if str(db_p) == ":memory:":
            return None
        try:
            pv = conn.execute("PRAGMA data_version").fetchone()
            data_ver = int(pv[0]) if pv else 0
        except sqlite3.Error:
            data_ver = 0
        return (
            str(db_p),
            self._path_stat_sig(db_p),
            self._path_stat_sig(Path(f"{db_p}-wal")),
            self._path_stat_sig(Path(f"{db_p}-journal")),
            data_ver,
            expected_identity,
            int(dim),
            bool(use_native),
        )

    @staticmethod
    def _validate_semantic_rows(
        rows: List[sqlite3.Row],
        expected_identity: str,
        dim: int,
        use_native: bool,
    ) -> Tuple[List[sqlite3.Row], np.ndarray]:
        valid_rows: List[sqlite3.Row] = []
        vecs: List[np.ndarray] = []
        for r in rows:
            blob = r["embedding"]
            if not blob:
                continue
            if r["model_digest"] != expected_identity or r["dimensions"] != dim or r["full_text"] != 1:
                continue
            actual_text_sha = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
            if r["text_sha256"] != actual_text_sha:
                continue
            actual_vec_sha = hashlib.sha256(blob).hexdigest()
            if r["vector_sha256"] != actual_vec_sha:
                continue
            doc_vec = unpack_vector(blob)
            if doc_vec.shape != (dim,) or not np.all(np.isfinite(doc_vec)):
                continue
            d_norm = float(np.linalg.norm(doc_vec))
            if d_norm <= 0 or not np.isfinite(d_norm):
                continue
            if use_native and abs(d_norm - 1.0) > 1e-3:
                continue
            valid_rows.append(r)
            vecs.append((doc_vec / d_norm).astype(np.float32, copy=False))
        if not vecs:
            return [], np.empty((0, dim), dtype=np.float32)
        return valid_rows, np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)

    def _get_or_build_semantic_matrix(
        self,
        conn: sqlite3.Connection,
        sig: tuple,
        expected_identity: str,
        dim: int,
        use_native: bool,
    ) -> Dict[str, Any]:
        # Match all parts except connection-local data_version unless DB stat differs;
        # still require data_version to detect cross-connection changes immediately.
        stat_key = sig[:4] + sig[5:]
        with self._vec_cache_lock:
            cached = self._semantic_matrix_cache
            if cached is not None and cached["stat_key"] == stat_key and cached["data_ver"] == sig[4]:
                return cached
        table_prefix = "main." if getattr(self, "_allow_semantic_matrix_cache", False) else ""
        try:
            rows = conn.execute(
                f"""
                SELECT c.id, c.doc_id, c.text, c.embedding,
                       p.text_sha256, p.model_digest, p.vector_sha256, p.dimensions, p.full_text
                FROM {table_prefix}chunks c JOIN {table_prefix}corpus_vector_provenance p ON p.chunk_id = c.id
                WHERE c.embedding IS NOT NULL AND p.model_digest = ? AND p.full_text = 1 AND p.dimensions = ?
                """,  # nosec B608
                (expected_identity, dim),
            ).fetchall()
        except sqlite3.Error:
            rows = conn.execute(
                """
                SELECT c.id, c.doc_id, c.text, c.embedding,
                       p.text_sha256, p.model_digest, p.vector_sha256, p.dimensions, p.full_text
                FROM chunks c JOIN corpus_vector_provenance p ON p.chunk_id = c.id
                WHERE c.embedding IS NOT NULL AND p.model_digest = ? AND p.full_text = 1 AND p.dimensions = ?
                """,
                (expected_identity, dim),
            ).fetchall()
        valid_rows, matrix = self._validate_semantic_rows(rows, expected_identity, dim, use_native)
        entry = {
            "stat_key": stat_key,
            "data_ver": sig[4],
            "chunk_ids": np.array([int(r["id"]) for r in valid_rows], dtype=np.int64),
            "doc_ids": np.array([int(r["doc_id"]) for r in valid_rows], dtype=np.int64),
            "matrix": matrix,
        }
        with self._vec_cache_lock:
            self._semantic_matrix_cache = entry
        return entry

    @contextmanager
    def query_embedding_scope(
        self,
        prefetch_queries: Optional[Collection[str]] = None,
        embed_model: Optional[str] = DEFAULT_EMBED_MODEL,
    ):
        """Scope request-local query vector reuse and optionally batch native query embeddings."""
        existing = _REQUEST_QUERY_VEC_CACHE.get()
        if existing is not None:
            cache_map = existing
            token = None
        else:
            cache_map = {}
            token = _REQUEST_QUERY_VEC_CACHE.set(cache_map)
        try:
            if prefetch_queries and embed_model and sys.platform == "darwin":
                self._prefetch_native_query_vectors(cache_map, list(prefetch_queries), embed_model)
            yield cache_map
        finally:
            if token is not None:
                _REQUEST_QUERY_VEC_CACHE.reset(token)

    def _prefetch_native_query_vectors(
        self,
        cache_map: Dict[Tuple[str, str], List[float]],
        queries: List[str],
        embed_model: str,
    ) -> None:
        clean_queries = [
            q_clean
            for q_clean in dict.fromkeys(normalize_vietnamese_text(q) for q in queries if q)
            if q_clean
        ]
        if len(clean_queries) < 2:
            return
        native_embed_models = {"bge-m3-mlx-fp16", "bge-m3-mlx", "native-bge"}
        if embed_model not in native_embed_models and "mlx" not in str(embed_model):
            # Check installed provenance digest before assuming native BGE
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        "SELECT model_digest FROM corpus_vector_provenance WHERE full_text=1 LIMIT 1"
                    ).fetchone()
                    installed_digest = row[0] if row else None
            except sqlite3.Error:
                installed_digest = None
            if installed_digest and installed_digest.startswith("ollama-sha256:"):
                return
            if os.getenv("EMBED_BACKEND") == "ollama":
                return
        elif os.getenv("EMBED_BACKEND") == "ollama":
            return

        from backend.native_embedding import BGE_NATIVE_IDENTITY, NativeEmbeddingClient, _ORIG_NATIVE_GET_EMBEDDING
        if NativeEmbeddingClient.get_embedding is not _ORIG_NATIVE_GET_EMBEDDING:
            return
        if not NativeEmbeddingClient.available():
            return
        expected_identity = BGE_NATIVE_IDENTITY
        try:
            with self._connection() as conn:
                compatible = conn.execute(
                    """
                    SELECT 1 FROM chunks c JOIN corpus_vector_provenance p ON p.chunk_id=c.id
                    WHERE c.embedding IS NOT NULL AND p.model_digest=? AND p.full_text=1 LIMIT 1
                    """,
                    (expected_identity,),
                ).fetchone()
            if not compatible:
                return
            vecs = NativeEmbeddingClient().get_embeddings_batch_cached(
                clean_queries,
                expected_identity=expected_identity,
            )
            for q_clean, vec in zip(clean_queries, vecs):
                if vec is not None:
                    cache_map[(q_clean, expected_identity)] = vec
        except Exception as exc:
            logger.debug("Batch query embedding prefetch skipped: %s", type(exc).__name__)

    def _get_tree_searcher(self, sidecar_path: Path):
        from backend.retrieval_tree import TreeSearcher
        key = (
            id(TreeSearcher),
            str(sidecar_path.resolve()),
            self._path_stat_sig(sidecar_path),
            str(self.db_path.resolve()),
            str(self._src_dir) if self._src_dir is not None else "",
            str(self._data_dir) if self._data_dir is not None else "",
        )
        with self._tree_searcher_lock:
            cached = self._tree_searcher_cache
            if cached is not None and cached[0] == key:
                return cached[1]
            ts = TreeSearcher(
                sidecar_path,
                source_db=self.db_path,
                src_dir=self._src_dir,
                data_dir=self._data_dir,
            )
            self._tree_searcher_cache = (key, ts)
            return ts

    def search_hybrid(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        embed_model: Optional[str] = DEFAULT_EMBED_MODEL,
        is_broad: bool = False,
        max_per_book: Optional[int] = None,
        document_id: Optional[int] = None,
        document_ids: Optional[Collection[int]] = None,
        enable_topic_routing: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Execute Hybrid Search combining FTS5 and Vector Search via Reciprocal Rank Fusion (RRF).
        Supports topic routing into document candidates with global fallback when scoped evidence appears inadequate under heuristic check.
        """
        with freshness_request_scope(), self.query_embedding_scope():
            return self._search_hybrid_scoped(
                query=query,
                top_k=top_k,
                embed_model=embed_model,
                is_broad=is_broad,
                max_per_book=max_per_book,
                document_id=document_id,
                document_ids=document_ids,
                enable_topic_routing=enable_topic_routing,
            )

    def _search_hybrid_scoped(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        embed_model: Optional[str] = DEFAULT_EMBED_MODEL,
        is_broad: bool = False,
        max_per_book: Optional[int] = None,
        document_id: Optional[int] = None,
        document_ids: Optional[Collection[int]] = None,
        enable_topic_routing: bool = True,
    ) -> List[Dict[str, Any]]:
        query_clean = normalize_vietnamese_text(query)
        if not query_clean:
            self.last_topic_routing = None
            return []

        # If explicit document scope or disabled topic routing, bypass candidate routing
        if document_id is not None or document_ids is not None or not enable_topic_routing:
            candidate_docs = (
                [document_id]
                if document_id is not None
                else (sorted(list(set(document_ids))) if document_ids else [])
            )
            self.last_topic_routing = {
                "applied": False,
                "explicit_scope": bool(document_id is not None or document_ids is not None),
                "document_id": document_id,
                "candidate_doc_ids": candidate_docs,
                "candidate_chunk_count": 0,
                "candidate_doc_count": 1 if document_id is not None else len(candidate_docs),
                "matched_topics": [],
                "parent_ids": [],
                "parent_labels": [],
                "fallback_to_global": False,
                "fallback_reason": None,
                "reason": "explicit_scope" if (document_id is not None or document_ids is not None) else "routing_disabled",
            }
            return self._execute_hybrid_search(
                query_clean=query_clean,
                top_k=top_k,
                embed_model=embed_model,
                is_broad=is_broad,
                max_per_book=max_per_book,
                document_id=document_id,
                document_ids=document_ids,
            )

        # 1b. Use valid adjacent sidecar retrieval tree by default before legacy routing
        sidecar_path = self.db_path.with_name("retrieval_tree.db")
        if sidecar_path.is_file():
            sig = self._sidecar_staleness_sig(sidecar_path)
            cached_stale = self._stale_sidecar_entry
            if cached_stale is not None and cached_stale[0] == sig:
                self.last_topic_routing = dict(cached_stale[1])
                return self._execute_hybrid_search(
                    query_clean=query_clean,
                    top_k=top_k,
                    embed_model=embed_model,
                    is_broad=is_broad,
                    max_per_book=max_per_book,
                    document_id=document_id,
                    document_ids=document_ids,
                )
            try:
                tree_searcher = self._get_tree_searcher(sidecar_path)
                results = tree_searcher.search_hybrid(
                    query=query_clean,
                    top_k=top_k,
                    embed_model=embed_model,
                    is_broad=is_broad,
                    max_per_book=max_per_book,
                    document_id=document_id,
                    document_ids=document_ids,
                    enable_topic_routing=enable_topic_routing,
                )
                routing = dict(tree_searcher.last_topic_routing) if tree_searcher.last_topic_routing else None
                self.last_topic_routing = routing
                if routing and routing.get("fallback_reason") == "stale_or_invalid_tree":
                    self._stale_sidecar_entry = (sig, dict(routing))
                else:
                    self._stale_sidecar_entry = None
                return results
            except Exception as exc:
                self._stale_sidecar_entry = None
                if isinstance(exc, (RuntimeError, TimeoutError, ConnectionError)):
                    raise
                logger.warning("Sidecar retrieval tree error (%s); falling back to legacy routing", exc)

        # Plan topic routing
        with self._connection() as conn:
            plan = self.topic_router.plan_routing(
                query_clean,
                conn=conn,
                db_path=self.db_path,
                document_id=document_id,
                document_ids=document_ids,
            )
            plan.setdefault("candidate_chunk_count", 0)
            plan.setdefault("candidate_doc_count", len(plan.get("candidate_doc_ids", [])))

        if not plan["applied"]:
            # Unrecognized topic, empty candidates, or DB unavailable -> global fallback
            self.last_topic_routing = plan
            return self._execute_hybrid_search(
                query_clean=query_clean,
                top_k=top_k,
                embed_model=embed_model,
                is_broad=is_broad,
                max_per_book=max_per_book,
                document_id=None,
                document_ids=None,
            )

        # Topic candidates confidently found: perform candidate-scoped search
        scoped_results = self._execute_hybrid_search(
            query_clean=query_clean,
            top_k=top_k,
            embed_model=embed_model,
            is_broad=is_broad,
            max_per_book=max_per_book,
            document_id=None,
            document_ids=plan["candidate_doc_ids"],
        )

        # Heuristic check for scoped evidence adequacy using shared evidence validator
        # Note: heuristic adequacy reduces risk of evidence loss but does not guarantee zero evidence loss
        from backend.rag_evidence_validator import has_relevant_evidence
        has_adequate_evidence = has_relevant_evidence(query_clean, scoped_results)

        if has_adequate_evidence:
            plan["fallback_to_global"] = False
            plan["fallback_reason"] = None
            self.last_topic_routing = plan
            return scoped_results

        # Scoped evidence appears inadequate under heuristic check: automatically fall back to global search
        global_results = self._execute_hybrid_search(
            query_clean=query_clean,
            top_k=top_k,
            embed_model=embed_model,
            is_broad=is_broad,
            max_per_book=max_per_book,
            document_id=None,
            document_ids=None,
        )
        plan["fallback_to_global"] = True
        plan["fallback_reason"] = "scoped_evidence_inadequate"
        self.last_topic_routing = plan
        return global_results

    def _execute_hybrid_search(
        self,
        query_clean: str,
        top_k: int = DEFAULT_TOP_K,
        embed_model: Optional[str] = DEFAULT_EMBED_MODEL,
        is_broad: bool = False,
        max_per_book: Optional[int] = None,
        document_id: Optional[int] = None,
        document_ids: Optional[Collection[int]] = None,
    ) -> List[Dict[str, Any]]:
        fts_results = self.search_fts(query_clean, limit=top_k * 3, document_id=document_id, document_ids=document_ids)
        semantic_results = []
        if embed_model:
            semantic_results = self.search_semantic(query_clean, embed_model=embed_model, limit=top_k * 3, document_id=document_id, document_ids=document_ids)

        query_concepts = extract_query_concepts(query_clean)
        query_diff_operands = extract_differential_operands(query_clean)

        def _content_relevance(text: str) -> float:
            score = 0.0
            if is_heading_or_toc_chunk(text):
                score -= 0.8

            if query_diff_operands:
                txt_no_q = text.replace(query_clean, "")
                cand_operands = extract_differential_operands(txt_no_q)
                has_match = any(
                    any(
                        c_op[0] == q_op[0]
                        and c_op[1] == q_op[1]
                        and c_op[2] == q_op[2]
                        and c_op[3] == q_op[3]
                        for c_op in cand_operands
                    )
                    for q_op in query_diff_operands
                )
                if has_match:
                    score += 0.5
                else:
                    all_cand = extract_differential_operands(text)
                    if any(
                        any(
                            c_op[0].upper() == q_op[0].upper()
                            and c_op[1].lower() == q_op[1].lower()
                            and (c_op[0] != q_op[0] or c_op[1] != q_op[1] or c_op[2] != q_op[2] or c_op[3] != q_op[3])
                            for c_op in all_cand
                        )
                        for q_op in query_diff_operands
                    ):
                        score -= 0.4
                    elif any(
                        any(
                            c_op[0] == q_op[0]
                            and c_op[1] == q_op[1]
                            and c_op[2] == q_op[2]
                            and c_op[3] == q_op[3]
                            for c_op in all_cand
                        )
                        for q_op in query_diff_operands
                    ):
                        score -= 0.4

            locally_attached, has_explanation, is_cat = check_local_definition_and_catalog(text, query_concepts)
            if locally_attached:
                score += 0.4
                if has_explanation:
                    score += 0.2
            elif is_cat:
                score -= 0.5
            else:
                t_low = text.lower()
                has_concept = any(cp.lower() in t_low for cp in query_concepts) if query_concepts else True
                if has_concept:
                    if any(k in t_low for k in ("định nghĩa", "khái niệm", "được định nghĩa là", "là giới hạn", "công thức", "tính chất", "nguyên lý")):
                        score += 0.15

            if len(text) > 100 and any(p in text for p in ('.', '!', '?', ';', '\n')):
                score += 0.1
            return score

        # Merge using Reciprocal Rank Fusion (RRF)
        # RRF_score(d) = sum( weight / (k + rank) )
        from backend.rag_evidence_validator import extract_numeric_content, extract_quote_supported_numbers
        query_nums, _ = extract_numeric_content(query_clean)

        def _query_number_coverage(text: str) -> float:
            if not query_nums or is_heading_or_toc_chunk(text):
                return 0.0
            body = re.sub(r"(?:\n\s*\d{1,4}\s*)+$", "", text.rstrip())
            if not body:
                return 0.0
            chunk_nums, _ = extract_quote_supported_numbers(body)
            matched = query_nums & chunk_nums
            return (len(matched) / len(query_nums)) if matched else 0.0

        chunk_map = {}
        rrf_scores = {}

        for item in fts_results:
            cid = item["chunk_id"]
            chunk_map[cid] = item
            rank = item["fts_rank"]
            score = FTS_WEIGHT * (1.0 / (RRF_K + rank))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score

        for item in semantic_results:
            cid = item["chunk_id"]
            if cid not in chunk_map:
                # Semantic-only candidate under partial native indexing: require genuine relevance
                sem_score = item.get("semantic_score", 0.0)
                content_rel = _content_relevance(item["text"])
                if sem_score < 0.52 or content_rel < 0:
                    continue
                chunk_map[cid] = item
            else:
                chunk_map[cid]["semantic_score"] = item["semantic_score"]
            rank = item["semantic_rank"]
            score = SEMANTIC_WEIGHT * (1.0 / (RRF_K + rank))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score

        # If only FTS was available, use FTS results with content relevance
        if not semantic_results and fts_results:
            combined = sorted(
                fts_results,
                key=lambda x: (
                    x.get("fts_score", 0.0)
                    + _content_relevance(x["text"]) * 10.0
                    + _query_number_coverage(x["text"]) * 3.0
                ),
                reverse=True,
            )
        else:
            def _hybrid_rank_score(cid: int) -> float:
                item = chunk_map[cid]
                base = rrf_scores[cid] * (1.0 + max(-0.8, _content_relevance(item["text"])))
                if query_nums:
                    has_strong_signal = (
                        item.get("fts_rank") is not None
                        or (item.get("semantic_score") or 0.0) >= 0.58
                    )
                    if has_strong_signal:
                        cov = _query_number_coverage(item["text"])
                        base += (cov * cov) * 0.032
                return base

            sorted_cids = sorted(
                rrf_scores.keys(),
                key=_hybrid_rank_score,
                reverse=True,
            )
            combined = []
            for cid in sorted_cids:
                item = chunk_map[cid].copy()
                item["hybrid_score"] = round(rrf_scores[cid], 5)
                combined.append(item)

        # Identical PDF copies must not consume separate evidence slots.
        unique = []
        seen_texts = set()
        for item in combined:
            text_key = " ".join(item["text"].split()).casefold()
            if text_key in seen_texts:
                continue
            seen_texts.add(text_key)
            unique.append(item)
        combined = unique

        # For a requested attribute, prefer passages that actually describe
        # that attribute. A subject repeated in a page header is insufficient.
        # Apply only when an explicit matching passage exists; synonyms-only
        # retrieval keeps the normal lexical/semantic path.
        attribute_groups = (
            (r'tính\s+chất|properties', r'tính\s+chất|properties'),
            (r'đặc\s+điểm|characteristics', r'đặc\s+điểm|characteristics'),
            (r'thành\s+phần|components', r'thành\s+phần|components'),
            (r'nguyên\s+tắc|principles', r'nguyên\s+tắc|principles'),
        )
        for query_pattern, source_pattern in attribute_groups:
            if re.search(query_pattern,query_clean,re.I):
                explicit = [item for item in combined if re.search(source_pattern,item['text'],re.I)
                            and not is_heading_or_toc_chunk(item['text'])]
                if explicit:
                    combined = explicit
                break

        # For broad queries, allow more chunks per book (up to 4) so multi-chapter concepts are retained
        book_limit = max_per_book if max_per_book is not None else (4 if is_broad else 2)
        hyb_idents = list(dict.fromkeys(re.findall(
            r"\b(?:[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Z]{2,}[A-Za-z0-9]*)\b",
            query_clean,
        )))

        def _chunk_idents(txt: str) -> set[str]:
            if len(hyb_idents) < 2:
                return set()
            matched = set()
            for ident in hyb_idents:
                if re.search(rf"\b{re.escape(ident)}\b", txt, re.I) or (
                    "-" in ident and re.search(rf"\b{re.escape(ident.replace('-', ' '))}\b", txt, re.I)
                ):
                    matched.add(ident.casefold())
            return matched

        diverse = []
        per_book = {}
        per_book_idents: dict[str, set[str]] = {}
        deferred_same_book = []
        for item in combined:
            rel = _content_relevance(item["text"])
            if rel < -0.4:
                continue
            filename = item["filename"]
            used_slots = per_book.get(filename, 0)
            if used_slots >= book_limit:
                continue
            c_idents = _chunk_idents(item["text"])
            covered_so_far = per_book_idents.get(filename, set())
            # When filling remaining slots in a book and multi-identifier coverage is possible,
            # defer redundant slots that repeat an already-covered identifier until uncovered ones are tried.
            if used_slots >= 1 and len(hyb_idents) >= 2 and c_idents and c_idents.issubset(covered_so_far):
                has_later_uncovered = any(
                    later is not item
                    and later["filename"] == filename
                    and _content_relevance(later["text"]) >= -0.4
                    and bool(_chunk_idents(later["text"]) - covered_so_far)
                    for later in combined
                )
                if has_later_uncovered:
                    deferred_same_book.append(item)
                    continue
            diverse.append(item)
            per_book[filename] = used_slots + 1
            if c_idents:
                per_book_idents.setdefault(filename, set()).update(c_idents)
            if len(diverse) >= top_k:
                break

        for item in deferred_same_book:
            if len(diverse) >= top_k:
                break
            filename = item["filename"]
            if per_book.get(filename, 0) >= book_limit:
                continue
            diverse.append(item)
            per_book[filename] = per_book.get(filename, 0) + 1

        # If top_k not reached, fill with remaining relevant candidates from matching books
        # but NEVER force unrelated filler or negative-relevance items just to reach top_k.
        if len(diverse) < top_k:
            for item in combined:
                if item in diverse:
                    continue
                rel = _content_relevance(item["text"])
                if rel < -0.2:
                    continue
                has_fts = item.get("fts_score") is not None and item.get("fts_score", 0.0) > 0.0
                has_sem = item.get("semantic_score") is not None and item.get("semantic_score", 0.0) >= 0.52
                if not (has_fts or has_sem):
                    continue
                diverse.append(item)
                if len(diverse) >= top_k:
                    break

        final_results = []
        seen_passages = set()
        for item in diverse:
            # Deduplicate similar passages
            key = (item["filename"], item["page_num"], item["chunk_index"])
            if key in seen_passages:
                continue
            seen_passages.add(key)
            
            # Sanitize content for safe prompt context
            item["safe_text"] = sanitize_for_prompt_context(item["text"])
            fname_lower = str(item.get("filename", "")).lower()
            if fname_lower.endswith((".docx", ".txt", ".md", ".markdown")):
                unit = "Đoạn"
            elif fname_lower.endswith((".png", ".jpg", ".jpeg")):
                unit = "Hình"
            else:
                unit = "Trang"
            item["citation_label"] = f"[{item['book_title']}, {unit} {item['page_num']}]"
            final_results.append(item)
            if len(final_results) >= top_k:
                break

        self._attach_page_quality_metadata(final_results)
        return final_results
