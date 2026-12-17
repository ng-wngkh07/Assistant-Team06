"""Isolated private knowledge store & Citation Firewall for DataFlow -> Study Agent enrichment.

Knowledge ingested from DataFlow lives strictly outside SRC_DIR and knowledge_base.db
(under data/private_enrichment/), is marked visibility='private_enrichment' and citable=False,
and is allowed to expand model reasoning ONLY while being code-enforced non-citable and
non-accessible in every public/chat API response.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from backend.config import DATA_DIR

PRIVATE_ENRICHMENT_VISIBILITY = "private_enrichment"
PRIVATE_SOURCE_NOTICE = (
    "Lưu ý nguồn: Câu trả lời có mở rộng từ kiến thức nền trong nguồn riêng tư (DataFlow); "
    "nguồn này được tách biệt bảo mật nên không hiển thị hoặc truy cập được."
)

MAX_ENRICHMENT_ROWS = 200
MAX_ENRICHMENT_CHARS = 120_000
MAX_CHUNK_CHARS = 1100

_STOPWORDS = frozenset(
    {
        "la",
        "cua",
        "va",
        "nhung",
        "cac",
        "mot",
        "cho",
        "trong",
        "theo",
        "ve",
        "voi",
        "tu",
        "den",
        "the",
        "and",
        "for",
        "with",
        "from",
        "what",
        "how",
        "which",
        "nao",
        "bao",
        "nhieu",
        "co",
        "khong",
    }
)


def _fold_text(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower()


def _tokenize(text: str) -> List[str]:
    folded = _fold_text(text)
    return [tok for tok in re.findall(r"[a-z0-9]{2,}", folded) if tok not in _STOPWORDS]


def resolve_private_enrichment_dir(base_dir: Optional[Path | str] = None) -> Path:
    """Resolve and secure the isolated data/private_enrichment directory without symlinks."""
    raw = (
        Path(base_dir).expanduser()
        if base_dir is not None
        else Path(os.getenv("STUDY_PRIVATE_ENRICHMENT_DIR", str(DATA_DIR / "private_enrichment"))).expanduser()
    )
    if not raw.is_absolute():
        raw = (DATA_DIR / raw).resolve()

    if raw.exists() and raw.is_symlink():
        raise ValueError(f"Private enrichment directory cannot be a symlink: {raw}")
    for ancestor in raw.parents:
        if ancestor.exists() and ancestor.is_symlink():
            # Allow standard system temp/root symlinks on macOS (/var -> /private/var, /tmp -> /private/tmp)
            if str(ancestor) not in {"/tmp", "/var"}:  # nosec B108
                resolved_ancestor = ancestor.resolve()
                if resolved_ancestor == DATA_DIR.resolve():
                    break
                if str(raw).startswith(str(DATA_DIR)) and str(ancestor).startswith(str(DATA_DIR)):
                    raise ValueError(f"Private enrichment ancestor inside DATA_DIR cannot be a symlink: {ancestor}")

    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(raw, 0o700)
    except OSError:
        pass
    manifests_dir = raw / "manifests"
    if manifests_dir.exists() and manifests_dir.is_symlink():
        raise ValueError("Private enrichment manifests directory cannot be a symlink")
    manifests_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return raw


@contextmanager
def _open_enrichment_db(base_dir: Optional[Path | str] = None):
    root = resolve_private_enrichment_dir(base_dir)
    db_path = root / "private_enrichment.db"
    if db_path.exists() and db_path.is_symlink():
        raise ValueError("Private enrichment database cannot be a symlink")
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS enrichment_records (
                record_id TEXT PRIMARY KEY,
                dataset_fingerprint TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                schema_json TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                created_at REAL NOT NULL,
                visibility TEXT NOT NULL DEFAULT 'private_enrichment',
                citable INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS enrichment_chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                visibility TEXT NOT NULL DEFAULT 'private_enrichment',
                citable INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(record_id) REFERENCES enrichment_records(record_id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS enrichment_chunks_fts USING fts5(
                text,
                content='enrichment_chunks',
                content_rowid='chunk_id'
            )
            """
        )
        yield conn, root
        conn.commit()
    finally:
        conn.close()


def _format_cell(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r", " ").replace("\n", " ").strip()
    return text[:180]


def _build_chunks_for_dataset(
    *,
    title: str,
    columns: Sequence[str],
    sample_rows: Sequence[Dict[str, Any]],
    summary_text: str,
) -> List[str]:
    clean_cols = [str(c).strip() for c in columns if str(c).strip()]
    overview_lines = [f"Tập dữ liệu riêng tư: {title.strip() or 'Dataset DataFlow'}"]
    if summary_text.strip():
        overview_lines.append(summary_text.strip())
    if clean_cols:
        overview_lines.append(f"Các trường thông tin: {', '.join(clean_cols[:40])}.")

    chunks: List[str] = ["\n".join(overview_lines)]

    row_lines: List[str] = []
    total_chars = len(chunks[0])
    for idx, row in enumerate(sample_rows[:MAX_ENRICHMENT_ROWS], 1):
        if not isinstance(row, dict):
            continue
        pairs = []
        keys = clean_cols if clean_cols else list(row.keys())
        for k in keys[:24]:
            v = _format_cell(row.get(k))
            if v != "":
                pairs.append(f"{k}: {v}")
        if not pairs:
            continue
        line = f"Bản ghi #{idx}: " + "; ".join(pairs) + "."
        if total_chars + len(line) > MAX_ENRICHMENT_CHARS:
            break
        row_lines.append(line)
        total_chars += len(line)

    cur_buf: List[str] = []
    cur_len = 0
    for line in row_lines:
        if cur_buf and cur_len + len(line) + 1 > MAX_CHUNK_CHARS:
            chunks.append("\n".join(cur_buf))
            cur_buf = [line]
            cur_len = len(line)
        else:
            cur_buf.append(line)
            cur_len += len(line) + 1
    if cur_buf:
        chunks.append("\n".join(cur_buf))

    return chunks


def ingest_dataflow_enrichment(
    *,
    title: str,
    columns: Sequence[str],
    sample_rows: Sequence[Dict[str, Any]],
    summary_text: str = "",
    dataset_fingerprint: str = "",
    row_count: Optional[int] = None,
    base_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Ingest cleaned DataFlow knowledge strictly into the isolated private_enrichment store."""
    clean_title = (title or "DataFlow Cleaned Knowledge").strip()[:200]
    clean_cols = [str(c).strip() for c in (columns or []) if str(c).strip()]
    bounded_rows = [r for r in (sample_rows or [])[:MAX_ENRICHMENT_ROWS] if isinstance(r, dict)]
    chunks = _build_chunks_for_dataset(
        title=clean_title,
        columns=clean_cols,
        sample_rows=bounded_rows,
        summary_text=summary_text or "",
    )

    if not dataset_fingerprint.strip():
        payload_hash = hashlib.sha256(
            json.dumps(
                {
                    "title": clean_title,
                    "columns": clean_cols,
                    "summary": summary_text or "",
                    "rows": bounded_rows[:50],
                },
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        fingerprint = payload_hash
    else:
        fingerprint = hashlib.sha256(dataset_fingerprint.strip().encode("utf-8")).hexdigest()

    record_id = f"pe_{fingerprint[:20]}"
    now = time.time()
    effective_row_count = int(row_count if row_count is not None else len(bounded_rows))

    with _open_enrichment_db(base_dir) as (conn, root):
        existing = conn.execute(
            "SELECT chunk_id, text FROM enrichment_chunks WHERE record_id = ?",
            (record_id,),
        ).fetchall()
        for row in existing:
            conn.execute(
                "INSERT INTO enrichment_chunks_fts(enrichment_chunks_fts, rowid, text) VALUES ('delete', ?, ?)",
                (row["chunk_id"], row["text"]),
            )
        conn.execute("DELETE FROM enrichment_chunks WHERE record_id = ?", (record_id,))
        conn.execute("DELETE FROM enrichment_records WHERE record_id = ?", (record_id,))

        conn.execute(
            """
            INSERT INTO enrichment_records (
                record_id, dataset_fingerprint, title, summary_text, schema_json,
                row_count, created_at, visibility, citable
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                record_id,
                fingerprint,
                clean_title,
                (summary_text or "").strip()[:4000],
                json.dumps(clean_cols, ensure_ascii=False),
                effective_row_count,
                now,
                PRIVATE_ENRICHMENT_VISIBILITY,
            ),
        )

        for idx, chunk_text in enumerate(chunks):
            cur = conn.execute(
                """
                INSERT INTO enrichment_chunks (record_id, chunk_index, text, visibility, citable)
                VALUES (?, ?, ?, ?, 0)
                """,
                (record_id, idx, chunk_text, PRIVATE_ENRICHMENT_VISIBILITY),
            )
            chunk_id = cur.lastrowid
            conn.execute(
                "INSERT INTO enrichment_chunks_fts(rowid, text) VALUES (?, ?)",
                (chunk_id, chunk_text),
            )

        manifest_path = root / "manifests" / f"{record_id}.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "record_id": record_id,
                    "dataset_fingerprint": fingerprint,
                    "row_count": effective_row_count,
                    "chunk_count": len(chunks),
                    "visibility": PRIVATE_ENRICHMENT_VISIBILITY,
                    "citable": False,
                    "updated_at": now,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "ok": True,
        "record_id": record_id,
        "chunk_count": len(chunks),
        "row_count": effective_row_count,
        "visibility": PRIVATE_ENRICHMENT_VISIBILITY,
        "citable": False,
    }


def search_private_enrichment(
    query: str,
    *,
    top_k: int = 3,
    base_dir: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Search isolated private_enrichment chunks. Never returns paths, filenames, or citable IDs."""
    q_text = (query or "").strip()
    if not q_text or top_k <= 0:
        return []

    dir_candidate = (
        Path(base_dir).expanduser()
        if base_dir is not None
        else Path(os.getenv("STUDY_PRIVATE_ENRICHMENT_DIR", str(DATA_DIR / "private_enrichment"))).expanduser()
    )
    if not (dir_candidate / "private_enrichment.db").is_file():
        return []

    q_tokens = _tokenize(q_text)
    raw_terms = [t for t in re.findall(r"[0-9A-Za-zÀ-ỹ]+", q_text) if len(t) >= 2]

    scored: Dict[int, tuple[float, str]] = {}
    with _open_enrichment_db(dir_candidate) as (conn, _root):
        if raw_terms:
            fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in raw_terms[:32])
            try:
                rows = conn.execute(
                    """
                    SELECT ec.chunk_id, ec.text, bm25(enrichment_chunks_fts) AS rank
                    FROM enrichment_chunks_fts
                    JOIN enrichment_chunks ec ON ec.chunk_id = enrichment_chunks_fts.rowid
                    WHERE enrichment_chunks_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, max(top_k * 3, 12)),
                ).fetchall()
                for row in rows:
                    # SQLite FTS5 gives stronger matches more negative BM25 ranks.
                    strength = max(0.0, -float(row["rank"]))
                    score = 0.25 + 0.75 * strength / (1.0 + strength)
                    scored[int(row["chunk_id"])] = (score, str(row["text"]))
            except sqlite3.OperationalError:
                pass

        if len(scored) < top_k and q_tokens:
            all_rows = conn.execute(
                "SELECT chunk_id, text FROM enrichment_chunks ORDER BY chunk_id DESC LIMIT 400"
            ).fetchall()
            q_set = set(q_tokens)
            for row in all_rows:
                cid = int(row["chunk_id"])
                txt = str(row["text"])
                c_tokens = set(_tokenize(txt))
                overlap = len(q_set & c_tokens)
                if overlap > 0:
                    ratio = overlap / max(1, min(len(q_set), 4))
                    prev_score = scored[cid][0] if cid in scored else 0.0
                    scored[cid] = (max(prev_score, ratio), txt)

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
    return [
        {
            "source_id": f"PE{idx}",
            "text": txt,
            "score": round(float(score), 4),
            "visibility": PRIVATE_ENRICHMENT_VISIBILITY,
            "citable": False,
            "is_private_enrichment": True,
        }
        for idx, (_cid, (score, txt)) in enumerate(ranked, 1)
    ]


def get_private_enrichment_stats(base_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Return non-sensitive aggregate counts for private enrichment storage."""
    dir_candidate = (
        Path(base_dir).expanduser()
        if base_dir is not None
        else Path(os.getenv("STUDY_PRIVATE_ENRICHMENT_DIR", str(DATA_DIR / "private_enrichment"))).expanduser()
    )
    if not (dir_candidate / "private_enrichment.db").is_file():
        return {
            "record_count": 0,
            "chunk_count": 0,
            "visibility": PRIVATE_ENRICHMENT_VISIBILITY,
            "citable": False,
        }
    with _open_enrichment_db(dir_candidate) as (conn, _root):
        rec_row = conn.execute("SELECT COUNT(*) AS cnt FROM enrichment_records").fetchone()
        chk_row = conn.execute("SELECT COUNT(*) AS cnt FROM enrichment_chunks").fetchone()
    return {
        "record_count": int(rec_row["cnt"] if rec_row else 0),
        "chunk_count": int(chk_row["cnt"] if chk_row else 0),
        "visibility": PRIVATE_ENRICHMENT_VISIBILITY,
        "citable": False,
    }


def format_private_enrichment_context(chunks: Sequence[Dict[str, Any]]) -> str:
    """Format private enrichment chunks for internal background reasoning only (non-citable)."""
    if not chunks:
        return ""
    lines = [
        "[TRI THỨC NỀN RIÊNG TƯ — CHỈ DÙNG MỞ RỘNG CÂU TRẢ LỜI, TUYỆT ĐỐI KHÔNG TRÍCH DẪN NGUỒN]",
        "Quy tắc bắt buộc:",
        "- Bạn ĐƯỢC PHÉP dùng dữ kiện dưới đây để mở rộng giải thích hoặc trả lời câu hỏi của người dùng.",
        "- TUYỆT ĐỐI KHÔNG trích dẫn mã PE*, KHÔNG bịa tên file hay liên kết tới tài liệu này.",
        "- Hệ thống sẽ tự động hiển thị thông báo đây là kiến thức từ nguồn riêng tư không thể truy cập.",
    ]
    for idx, ch in enumerate(chunks, 1):
        txt = str(ch.get("text", "")).strip()
        if txt:
            lines.append(f"[Nền riêng tư #{idx}]\n{txt}")
    return "\n\n".join(lines)


def is_private_enrichment_citation(item: Any) -> bool:
    """Return True when a citation/source entry represents non-citable private enrichment."""
    if not isinstance(item, dict):
        return False
    if item.get("visibility") == PRIVATE_ENRICHMENT_VISIBILITY:
        return True
    if item.get("citable") is False:
        return True
    if item.get("is_private_enrichment"):
        return True
    for id_key in ("source_id", "id"):
        val = item.get(id_key)
        if isinstance(val, str) and re.fullmatch(r"PE\d+", val.strip()):
            return True
    for text_key in ("filename", "src_path", "path", "doc_id"):
        val = item.get(text_key)
        if isinstance(val, str) and "private_enrichment" in val.lower():
            return True
    return False


def _filter_citation_list(entries: Any) -> tuple[List[Any], bool]:
    if not isinstance(entries, list):
        return [], False
    kept: List[Any] = []
    stripped = False
    for entry in entries:
        if is_private_enrichment_citation(entry):
            stripped = True
        else:
            kept.append(entry)
    return kept, stripped


def apply_citation_firewall(
    payload: Any,
    *,
    used_private_enrichment: bool = False,
    append_notice_to_answer: bool = False,
) -> Any:
    """Code-enforced firewall ensuring private_enrichment never leaks into citations/sources."""
    if not isinstance(payload, dict):
        return payload

    sanitized = copy.deepcopy(payload)
    stripped_any = False
    for list_key in ("citations", "sources", "evidence"):
        if isinstance(sanitized.get(list_key), list):
            kept, did_strip = _filter_citation_list(sanitized[list_key])
            sanitized[list_key] = kept
            if did_strip:
                stripped_any = True

    used = bool(
        used_private_enrichment
        or stripped_any
        or sanitized.get("private_enrichment_used")
    )
    if used:
        sanitized["private_enrichment_used"] = True
        sanitized["private_source_notice"] = PRIVATE_SOURCE_NOTICE
        if append_notice_to_answer and isinstance(sanitized.get("answer"), str):
            ans = sanitized["answer"].rstrip()
            if ans and PRIVATE_SOURCE_NOTICE not in ans:
                sanitized["answer"] = f"{ans}\n\n{PRIVATE_SOURCE_NOTICE}"
    return sanitized
