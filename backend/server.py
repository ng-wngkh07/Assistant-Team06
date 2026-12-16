import asyncio
import base64
from collections import OrderedDict
import contextvars
from contextlib import asynccontextmanager, contextmanager
import hashlib
import json
import logging
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Literal

from fastapi import FastAPI, BackgroundTasks, HTTPException, Query, Response, Request
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.config import (
    BASE_DIR, DATA_DIR, DB_PATH, SRC_DIR, DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, TRAINED_MODEL_NAME,
    DEFAULT_TOP_K, SERVER_HOST, SERVER_PORT, OLLAMA_AUX_CHAT_MODEL, is_src_auto_watch_enabled
)
from backend.indexer import KnowledgeIndexer, corpus_writer_lock
from backend.src_watcher import SrcWatcher
from backend.searcher import HybridSearcher
from backend.rag_agent import PsychologyAgent
from backend.ollama_client import OllamaClient
from backend.trained_client import TrainedModelClient
from backend.history import HistoryStore

from backend.runtime_health import probe_mlx_runtime, runtime_failure_message
from backend.response_projection import (
    project_chat_payload,
    project_public_response,
    sanitize_error_detail,
)
from backend.topic_summarizer import TopicSummarizer
from backend.gpu_lock import gpu_coordinator, GPUBusyError
from backend.document_lookup import DocumentLookup
from backend.dialogue import account_dialogue_gate, acquire_inference, dialogue_gate, dialogue_intent, DialogueBusyError, BUSY_TEXT
from backend.qa_calc import classify_calc_query, resolve_enabled_calc_topics
from backend import timetable_store, timetable_vision, timetable_ics
from backend.practice import IdleBankSeeder, PracticeGenerationError, PracticeService, PracticeSessionNotFound
from backend.learning import LearningService
from backend.study_materials import study_material_manager, StudyMaterialError, StudyMaterialIndexError
from backend.input_policy import (
    validate_query_text,
    validate_chat_history,
    validate_identifier,
    validate_topic_input,
)

logger = logging.getLogger("psychology_agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from backend.accounts import AccountMiddleware, loopback, router as _account_router, private_dir
from backend.account_services import AccountService, make_material_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    watcher = src_watcher
    if watcher is not None and (is_src_auto_watch_enabled() or watcher.is_enabled()):
        if not watcher.start():
            logger.warning("Managed SrcWatcher could not start because a previous worker is still draining.")
    start_warmup = getattr(TrainedModelClient, "start_startup_warmup", None)
    if callable(start_warmup):
        start_warmup()
    seeder = None
    if os.environ.get("STUDY_IDLE_BANK_SEED", "").strip().lower() in {"1", "true"}:
        seeder = IdleBankSeeder(
            learning_service=learning_service,
            gpu_coordinator=gpu_coordinator,
            dialogue_gate=dialogue_gate,
            model=DEFAULT_CHAT_MODEL,
            target_per_topic=2,
        )
        seeder.start()
    try:
        yield
    finally:
        if seeder is not None:
            seeder.stop(timeout=2.0)
        stop_warmup = getattr(TrainedModelClient, "stop_startup_warmup", None)
        if callable(stop_warmup):
            stop_warmup(timeout=2.0)
        evict_worker = getattr(TrainedModelClient, "evict_stream_worker", None)
        if callable(evict_worker):
            evict_worker()
        if watcher is not None:
            stopped = watcher.stop(timeout=5.0)
            if not stopped:
                logger.error("Managed SrcWatcher did not finish stopping within bounded 5.0s shutdown window.")


app = FastAPI(title="Local Multi-domain Study Agent", version="1.0.0", lifespan=lifespan)

app.add_middleware(AccountMiddleware)
app.include_router(_account_router)

@app.exception_handler(RequestValidationError)
async def custom_validation_exception_handler(request: Request, exc: RequestValidationError):
    """Sanitize error messages so invalid Unicode surrogates or raw malicious input never fail JSON encoding."""
    def _sanitize(val: Any) -> Any:
        if isinstance(val, str):
            return val.encode("utf-8", "replace").decode("utf-8", "replace")
        elif isinstance(val, (list, tuple)):
            return [_sanitize(x) for x in val]
        elif isinstance(val, dict):
            return {k: _sanitize(v) for k, v in val.items()}
        return val

    safe_errors = []
    for err in exc.errors():
        safe_errors.append({
            "type": _sanitize(err.get("type", "value_error")),
            "loc": _sanitize(err.get("loc", ())),
            "msg": _sanitize(str(err.get("msg", "Dữ liệu đầu vào không hợp lệ."))),
        })
    return JSONResponse(status_code=422, content={"detail": safe_errors})

from backend.request_admission import (
    MAX_POST_BODY_BYTES,
    MAX_UPLOAD_BODY_BYTES,
    RequestBodyLimitMiddleware,
)

# Register outermost so early Content-Length and streamed byte caps run before body reads.
app.add_middleware(RequestBodyLimitMiddleware)

# Mount static files
STATIC_DIR = BASE_DIR / "frontend"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

indexer = KnowledgeIndexer()
searcher = HybridSearcher()
document_lookup = DocumentLookup()
agent = PsychologyAgent(searcher=searcher)
src_watcher = SrcWatcher(src_dir=SRC_DIR, db_path=DB_PATH, data_dir=DATA_DIR)
practice_service = PracticeService(searcher=searcher, document_lookup=document_lookup, enable_verified_bank=True)
practice_service = AccountService(
    practice_service,
    lambda: PracticeService(searcher=searcher, document_lookup=document_lookup, enable_verified_bank=True),
)
learning_service = AccountService(LearningService(document_lookup=document_lookup, practice_service=practice_service, searcher=searcher), lambda: LearningService(document_lookup=document_lookup, practice_service=practice_service.current(), searcher=searcher))
study_material_manager = AccountService(study_material_manager, make_material_manager)
import os

_history_store: Optional[HistoryStore] = None

def get_history_store() -> HistoryStore:
    global _history_store
    scoped = private_dir()
    if scoped is not None:
        return HistoryStore(scoped / "history.db")
    if _history_store is None:
        db_path = os.environ.get("HISTORY_DB_PATH")
        _history_store = HistoryStore(Path(db_path) if db_path else DATA_DIR / "history.db")
    return _history_store

def set_history_store(store: HistoryStore) -> None:
    global _history_store
    _history_store = store
    summarizer.history_store = store

class _LazyHistoryStore:
    def __getattr__(self, name):
        return getattr(get_history_store(), name)

history_store = _LazyHistoryStore()
ollama = OllamaClient()
summarizer = TopicSummarizer(history_store=history_store)

class ChatRequest(BaseModel):
    query: str
    chat_history: Optional[List[Dict[str, Any]]] = None
    processing_level: Literal["auto", "standard", "careful"] = "standard"
    answer_mode: Literal["quick", "steps", "compare", "summary", "step_by_step", "comparison", "normal"] = "quick"
    explanation_mode: Optional[Literal["quick", "steps", "compare", "summary", "step_by_step", "comparison", "normal"]] = None
    isolate_context: Optional[bool] = False
    temperature: Optional[float] = Field(default=0.2, ge=0, le=1)
    save_history: Optional[bool] = True
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    source_document_id: Optional[int] = Field(default=None, ge=1)
    source_page_num: Optional[int] = Field(default=None, ge=1)
    attachment_filename: Optional[str] = None
    material_id: Optional[str] = None

    @field_validator("query")
    @classmethod
    def check_query(cls, v: str) -> str:
        return validate_query_text(v)

    @field_validator("chat_history")
    @classmethod
    def check_chat_history(cls, v: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, str]]]:
        return validate_chat_history(v)

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v: Optional[str]) -> Optional[str]:
        return validate_identifier(v, "session_id")

    @field_validator("request_id")
    @classmethod
    def check_request_id(cls, v: Optional[str]) -> Optional[str]:
        return validate_identifier(v, "request_id")

    @model_validator(mode='after')
    def paired_source(self):
        if self.source_page_num is not None and self.source_document_id is None and not self.material_id:
            raise ValueError('Chọn tài liệu cho trang nguồn.')
        if self.explanation_mode:
            self.answer_mode = self.explanation_mode
        self.answer_mode = {
            "summary": "quick",
            "step_by_step": "steps",
            "comparison": "compare",
        }.get(self.answer_mode, self.answer_mode)
        return self


QueryRequest = ChatRequest


def requested_source_scope(req):
    material_id = getattr(req, "material_id", None)
    source_doc_id = req.source_document_id

    # 1. Identifier conflict check: cannot supply both shared and private ID
    if source_doc_id is not None and material_id:
        raise HTTPException(
            status_code=400,
            detail="Không thể kết hợp tài liệu dùng chung và tài liệu riêng trong cùng một truy vấn."
        )

    # 2. Explicit filename-only fallback if neither ID is supplied (do not inherit old session scope)
    if source_doc_id is None and not material_id and getattr(req, "attachment_filename", None):
        target_fn = req.attachment_filename
        private_mats = []
        try:
            all_mats = study_material_manager.list_materials()
            private_mats = [
                m for m in all_mats
                if m.get("filename") == target_fn or Path(m.get("filename", "")).name == target_fn
            ]
        except Exception:
            private_mats = []

        if len(private_mats) == 1:
            material_id = private_mats[0]["id"]
            req.material_id = material_id
        elif len(private_mats) > 1:
            raise HTTPException(
                status_code=400,
                detail="Có nhiều tài liệu riêng trùng tên tệp. Vui lòng cung cấp mã tài liệu (material_id) cụ thể."
            )
        else:
            inspect_fn = getattr(document_lookup, "inspect_document_status", None)
            if callable(inspect_fn):
                info = inspect_fn(filename=target_fn)
                if not info.get("fresh"):
                    if info.get("status") in {"needs_update", "missing_source", "error"}:
                        raise HTTPException(
                            status_code=409,
                            detail=info.get("message") or "Tài liệu đính kèm đã thay đổi hoặc thiếu tệp nguồn. Hãy cập nhật chỉ mục.",
                        )
                    raise HTTPException(
                        status_code=404,
                        detail="Không tìm thấy tài liệu đính kèm đã chọn. Hãy chọn lại từ thư viện.",
                    )
                source_doc_id = info["doc"]["id"]
            else:
                found = document_lookup.document_by_filename(target_fn)
                if not found:
                    raise HTTPException(
                        status_code=404,
                        detail="Không tìm thấy tài liệu đính kèm đã chọn. Hãy chọn lại từ thư viện."
                    )
                source_doc_id = found["id"]

    # 3. Session follow-up resolution if no ID or explicit filename is supplied
    if source_doc_id is None and not material_id and getattr(req, "session_id", None):
        sess = history_store.get_session(req.session_id)
        if sess and sess.get("turns"):
            for turn in reversed(sess["turns"]):
                scope = turn.get("search_scope") or {}
                if scope.get("material_id"):
                    material_id = scope.get("material_id")
                    req.material_id = material_id
                    if not getattr(req, "attachment_filename", None):
                        req.attachment_filename = scope.get("attachment_filename")
                    break
                elif scope.get("document_id") or scope.get("attachment_filename"):
                    source_doc_id = scope.get("document_id")
                    if not getattr(req, "attachment_filename", None):
                        req.attachment_filename = scope.get("attachment_filename")
                    break

    # 4. Handle account-private material
    if material_id:
        try:
            mat = study_material_manager.get_material(material_id)
        except Exception as exc:
            logger.warning("Error fetching private material %s: %s", material_id, exc)
            mat = None

        if not mat:
            raise HTTPException(
                status_code=404,
                detail="Không tìm thấy tài liệu riêng đã chọn hoặc tài liệu đã bị xóa."
            )

        if getattr(req, "attachment_filename", None):
            mat_fn = mat.get("filename", "")
            if req.attachment_filename != mat_fn and req.attachment_filename != Path(mat_fn).name:
                raise HTTPException(
                    status_code=400,
                    detail="Tệp đính kèm và tài liệu nguồn không khớp. Hãy chọn lại tài liệu."
                )
        if not getattr(req, "attachment_filename", None) and mat.get("filename"):
            req.attachment_filename = mat["filename"]

        total_pages = int(mat.get("total_pages", 1) or 1)
        if req.source_page_num is not None:
            if req.source_page_num < 1 or req.source_page_num > total_pages:
                raise HTTPException(
                    status_code=404,
                    detail=f"Trang {req.source_page_num} vượt quá tổng số trang ({total_pages}) của tài liệu."
                )
            page = (None, req.source_page_num)
        else:
            page = None

        try:
            if hasattr(study_material_manager, "verify_cas_integrity"):
                study_material_manager.verify_cas_integrity(material_id)
        except Exception as exc:
            logger.warning("CAS integrity check failed for %s: %s", material_id, exc)
            raise HTTPException(
                status_code=404,
                detail="Tệp gốc của tài liệu riêng bị thiếu hoặc không toàn vẹn."
            )

        return page, None

    # 5. Handle shared library document
    if source_doc_id is not None:
        inspect_fn = getattr(document_lookup, "inspect_document_status", None)
        if callable(inspect_fn):
            info = inspect_fn(doc_id=source_doc_id)
            if not info.get("fresh"):
                if info.get("status") in {"needs_update", "missing_source", "error"}:
                    raise HTTPException(
                        status_code=409,
                        detail=info.get("message") or "Tài liệu nguồn đã chọn hiện không khớp với bản trên đĩa. Vui lòng cập nhật chỉ mục hoặc chọn tài liệu khác.",
                    )
                raise HTTPException(status_code=404, detail='Không tìm thấy tài liệu hoặc trang nguồn đã chọn.')
            doc = info["doc"]
        else:
            doc = document_lookup.document(source_doc_id)
            if not doc:
                raise HTTPException(status_code=404, detail='Không tìm thấy tài liệu hoặc trang nguồn đã chọn.')
        if req.source_page_num is not None and req.source_page_num > doc['total_pages']:
            raise HTTPException(status_code=404, detail='Không tìm thấy tài liệu hoặc trang nguồn đã chọn.')
        if getattr(req, "attachment_filename", None) and req.attachment_filename != doc.get("filename"):
            raise HTTPException(status_code=400, detail='Tệp đính kèm và tài liệu nguồn không khớp. Hãy chọn lại tài liệu.')
        if not getattr(req, "attachment_filename", None) and doc.get("filename"):
            req.attachment_filename = doc["filename"]
        page = (source_doc_id, req.source_page_num) if req.source_page_num is not None else None
        return page, source_doc_id

    return None, None


def requested_source_page(req):
    """Backward-compatible helper for callers that need only a page selection."""
    return requested_source_scope(req)[0]


class IndexRequest(BaseModel):
    force: bool = False
    ocr: bool = True


async def locked_history_mutation(method, *args):
    def mutate():
        method_name = getattr(method, "__name__", None)
        session_id_arg = args[0] if method_name == "delete_session" and args and isinstance(args[0], str) else None
        with _session_turn_guard(session_id_arg):
            with account_dialogue_gate(dialogue_gate).acquire():
                if private_dir() is None and method_name == "clear":
                    with _ACTIVE_CHAT_SESSIONS_GUARD:
                        if any(scope_key is None for scope_key, _ in _ACTIVE_CHAT_SESSIONS):
                            raise DialogueBusyError(BUSY_TEXT)
                return method(*args)
    try:
        return await run_in_threadpool(mutate)
    except DialogueBusyError as exc:
        raise HTTPException(status_code=409, detail=sanitize_error_detail(str(exc)), headers={"Retry-After": "2"})


from backend.routes.learning_routes import (
    router as _learning_router,
    PracticeGenerateRequest,
    PracticeAnswerRequest,
    LearningGenerateRequest,
    LearningExercisesRequest,
    generate_practice,
    list_practice_examples,
    answer_practice,
    get_learning_topics,
    generate_learning,
    list_learning_exercises,
)
from backend.routes.material_routes import (
    router as _material_router,
    MaterialUploadRequest,
    MaterialLibraryGenerateRequest,
    MaterialLibraryInspectRequest,
    upload_and_generate_materials,
    inspect_library_document_endpoint,
    generate_materials_from_library,
    get_study_material_documents,
    download_study_material_file,
    get_study_material,
)
from backend.routes.document_routes import (
    router as _document_router,
    list_documents,
    lookup_documents,
    document_source_preview,
    open_document_pdf,
    open_document_page_image,
)
from backend.routes.ocr_routes import (
    router as _ocr_router,
    OCRReviewRequest,
    OCRRegionReviewRequest,
    OCRRunPageRequest,
    list_ocr_reviews,
    submit_ocr_review,
    submit_ocr_region_review,
    get_ocr_page_image,
    run_ocr_page,
    get_ocr_locator,
)
from backend.routes.timetable_routes import (
    router as _timetable_router,
    TIME_PATTERN,
    TimetableExtractRequest,
    TimetableConfirmEntry,
    TimetableConfirmRequest,
    TimetableManualEntryRequest,
    get_timetable,
    extract_timetable,
    confirm_timetable,
    get_timetable_draft,
    get_timetable_image,
    add_timetable_manual_entry,
    delete_timetable_entry,
    clear_timetable,
    export_timetable_ics,
)
from backend.routes.session_routes import (
    router as _session_router,
    SessionCreateRequest,
    SessionRenameRequest,
    SessionSummarizeRequest,
    list_history,
    get_history,
    delete_history,
    clear_history,
    list_sessions,
    create_session,
    search_sessions,
    get_session,
    rename_session,
    delete_session,
    clear_all_sessions,
    summarize_session,
)

from backend.routes.dataflow_bridge_routes import (
    router as _dataflow_bridge_router,
)

for _subrouter in (
    _learning_router,
    _material_router,
    _document_router,
    _ocr_router,
    _timetable_router,
    _session_router,
    _dataflow_bridge_router,
):
    app.router.routes.extend(_subrouter.routes)
if hasattr(app.router, "_mark_routes_changed"):
    app.router._mark_routes_changed()



@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        from backend.accounts import account_id
        scope = account_id.get() or "local"
        content = index_html.read_text(encoding="utf-8").replace("</head>", f'<meta name="study-account-scope" content="{scope}"></head>')
        return HTMLResponse(content=content, headers={"Cache-Control": "no-store", "Vary": "Cookie"})
    return HTMLResponse(content="<h1>Study QA Agent Backend Running</h1><p>index.html not found in frontend/</p>")


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    icon = STATIC_DIR / "logo.jpg"
    if icon.is_file():
        return FileResponse(path=str(icon), media_type="image/jpeg")
    return Response(status_code=204)

def _requires_mlx_model():
    from backend.model_resolver import is_mlx_model
    return is_mlx_model(DEFAULT_CHAT_MODEL)


def _inference_model_available(mlx_available, models):
    from backend.model_resolver import reject_retired_model
    try:
        reject_retired_model(DEFAULT_CHAT_MODEL)
    except ValueError:
        return False
    if _requires_mlx_model():
        return mlx_available
    return any(model.get("name") in {DEFAULT_CHAT_MODEL, DEFAULT_CHAT_MODEL + ":latest"}
               for model in models)


_INDEX_COVERAGE_LOCK = threading.Lock()
_INDEX_COVERAGE_CACHE: Dict[Any, Dict[str, Any]] = {}
_INDEX_COVERAGE_INFLIGHT: Dict[Any, threading.Event] = {}
_INSTALLED_DIGEST_CACHE: Dict[Any, Optional[str]] = {}

_STATUS_SUMMARY_LOCK = threading.Lock()
_STATUS_SUMMARY_CACHE: "OrderedDict[Any, tuple[float, Dict[str, Any]]]" = OrderedDict()
_STATUS_SUMMARY_INFLIGHT: Dict[Any, threading.Event] = {}
_STATUS_SUMMARY_TTL_SECONDS = 5.0
_STATUS_SUMMARY_MAX_ENTRIES = 8
_MAX_WATCHER_STATE_HASH_BYTES = 16 * 1024 * 1024


def _stat_signature(path: Path):
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _read_edge_bytes(path: Path) -> tuple[bytes, bytes]:
    try:
        with path.open("rb") as fh:
            head = fh.read(100)
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            tail = b""
            if size > 0:
                fh.seek(max(0, size - 64))
                tail = fh.read(64)
            return head, tail
    except OSError:
        return b"", b""


def _db_file_signature(db_path: Path):
    resolved = db_path.resolve()
    main_stat = _stat_signature(resolved)
    if main_stat is None:
        return None
    main_head, _ = _read_edge_bytes(resolved)
    wal_path = Path(f"{resolved}-wal")
    wal_stat = _stat_signature(wal_path)
    # SQLite can leave a 0-byte -wal file when opening a WAL DB for read-only queries.
    if wal_stat is not None and wal_stat[2] == 0:
        wal_stat = None
    wal_head, wal_tail = _read_edge_bytes(wal_path) if wal_stat is not None else (b"", b"")
    journal_stat = _stat_signature(Path(f"{resolved}-journal"))
    if journal_stat is not None and journal_stat[2] == 0:
        journal_stat = None
    return (str(resolved), main_stat, main_head, wal_stat, wal_head[:32], wal_tail, journal_stat)


def _watcher_state_signature(state_path: Path):
    try:
        resolved = state_path.resolve()
    except OSError:
        resolved = state_path
    st = _stat_signature(resolved)
    if st is None:
        return (str(resolved), None, None)
    digest: Optional[str] = None
    if st[2] <= _MAX_WATCHER_STATE_HASH_BYTES:
        try:
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        except OSError:
            return (str(resolved), None, None)
    return (str(resolved), st, digest)


def _method_cache_identity(obj: Any, attr_name: str):
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, dict) and attr_name in inst_dict:
        return ("inst", id(inst_dict[attr_name]))
    return ("cls", id(getattr(type(obj), attr_name, None)))


def _cached_library_status_summary() -> Dict[str, Any]:
    """Return shared library status summary, coalesced and keyed on DB + watcher drift state."""
    target = indexer

    def _compute_summary() -> Dict[str, Any]:
        summary_fn = getattr(target, "get_status_summary", None)
        if callable(summary_fn):
            res = summary_fn()
        else:
            full_status = target.get_status()
            res = {k: v for k, v in full_status.items() if k != "documents"} if isinstance(full_status, dict) else full_status
        return dict(res) if isinstance(res, dict) else {}

    inst_dict = getattr(target, "__dict__", {})
    has_unkeyed_override = isinstance(inst_dict, dict) and (
        "get_connection" in inst_dict or "_load_watcher_sync_flags" in inst_dict
    )
    raw_db_path = getattr(target, "db_path", None)
    db_sig = _db_file_signature(Path(raw_db_path)) if raw_db_path is not None else None
    if db_sig is None or has_unkeyed_override:
        return _compute_summary()

    state_path = Path(raw_db_path).resolve().parent / "runtime" / "src_watcher_state.json"
    watcher_sig = _watcher_state_signature(state_path)
    cache_key = (
        id(target),
        type(target),
        _method_cache_identity(target, "get_status_summary"),
        _method_cache_identity(target, "_load_watcher_sync_flags"),
        db_sig,
        watcher_sig,
    )

    now = time.monotonic()
    with _STATUS_SUMMARY_LOCK:
        cached = _STATUS_SUMMARY_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _STATUS_SUMMARY_TTL_SECONDS:
            _STATUS_SUMMARY_CACHE.move_to_end(cache_key)
            return dict(cached[1])
        event = _STATUS_SUMMARY_INFLIGHT.get(cache_key)
        if event is None:
            event = threading.Event()
            _STATUS_SUMMARY_INFLIGHT[cache_key] = event
            leader = True
        else:
            leader = False

    if not leader:
        event.wait()
        now_after = time.monotonic()
        with _STATUS_SUMMARY_LOCK:
            cached = _STATUS_SUMMARY_CACHE.get(cache_key)
            if cached is not None and (now_after - cached[0]) < _STATUS_SUMMARY_TTL_SECONDS:
                _STATUS_SUMMARY_CACHE.move_to_end(cache_key)
                return dict(cached[1])
        return _compute_summary()

    try:
        result = _compute_summary()
        with _STATUS_SUMMARY_LOCK:
            _STATUS_SUMMARY_CACHE[cache_key] = (time.monotonic(), dict(result))
            _STATUS_SUMMARY_CACHE.move_to_end(cache_key)
            while len(_STATUS_SUMMARY_CACHE) > _STATUS_SUMMARY_MAX_ENTRIES:
                _STATUS_SUMMARY_CACHE.popitem(last=False)
        return dict(result)
    finally:
        with _STATUS_SUMMARY_LOCK:
            _STATUS_SUMMARY_INFLIGHT.pop(cache_key, None)
            event.set()


def _cached_installed_digest(db_path: Path, db_sig) -> Optional[str]:
    if db_sig is not None:
        with _INDEX_COVERAGE_LOCK:
            if db_sig in _INSTALLED_DIGEST_CACHE:
                return _INSTALLED_DIGEST_CACHE[db_sig]
    installed_digest = None
    with sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        try:
            row = db.execute("SELECT model_digest FROM corpus_vector_provenance WHERE full_text=1 LIMIT 1").fetchone()
            if row:
                installed_digest = row[0]
        except sqlite3.Error:
            pass
    if db_sig is not None:
        with _INDEX_COVERAGE_LOCK:
            if len(_INSTALLED_DIGEST_CACHE) >= 8:
                _INSTALLED_DIGEST_CACHE.clear()
            _INSTALLED_DIGEST_CACHE[db_sig] = installed_digest
    return installed_digest


def _resolve_configured_embed_identities(installed_digest: Optional[str], default_embed_model: str):
    actual_identity = None
    try:
        if installed_digest and installed_digest.startswith("ollama-sha256:"):
            actual_identity = ollama.embedding_identity(default_embed_model)
            expected_identity = actual_identity
        elif installed_digest and installed_digest.startswith("bge-m3-mlx-fp16@"):
            if sys.platform != 'darwin':
                actual_identity = None
                expected_identity = None
            else:
                from backend.native_embedding import BGE_NATIVE_IDENTITY, NativeEmbeddingClient
                actual_identity = NativeEmbeddingClient().get_status_identity()
                expected_identity = actual_identity if actual_identity == BGE_NATIVE_IDENTITY else None
        elif os.getenv("EMBED_BACKEND") == "ollama" or sys.platform != 'darwin':
            actual_identity = ollama.embedding_identity(default_embed_model)
            expected_identity = actual_identity
        else:
            from backend.native_embedding import BGE_NATIVE_IDENTITY, NativeEmbeddingClient
            actual_identity = NativeEmbeddingClient().get_status_identity()
            expected_identity = actual_identity if actual_identity == BGE_NATIVE_IDENTITY else None
    except Exception as exc:
        logger.debug('Embedding identity unavailable during coverage check: %s', type(exc).__name__)
        expected_identity = None
    return actual_identity, expected_identity


def _configured_index_coverage():
    """Check actual embedding bytes off the event loop, independently of QA."""
    from backend import vector_integrity
    from backend.config import DB_PATH, DEFAULT_EMBED_MODEL

    db_path = Path(DB_PATH)
    db_sig = _db_file_signature(db_path)
    installed_digest = _cached_installed_digest(db_path, db_sig)
    actual_identity, expected_identity = _resolve_configured_embed_identities(
        installed_digest, DEFAULT_EMBED_MODEL
    )
    if db_sig is None:
        with sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            result = vector_integrity.index_coverage(db, expected_identity)
            result['configured_model_identity'] = actual_identity
            return result

    cache_key = (db_sig, installed_digest, expected_identity, actual_identity)
    with _INDEX_COVERAGE_LOCK:
        cached = _INDEX_COVERAGE_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
        event = _INDEX_COVERAGE_INFLIGHT.get(cache_key)
        if event is None:
            event = threading.Event()
            _INDEX_COVERAGE_INFLIGHT[cache_key] = event
            leader = True
        else:
            leader = False

    if not leader:
        event.wait()
        with _INDEX_COVERAGE_LOCK:
            cached = _INDEX_COVERAGE_CACHE.get(cache_key)
            if cached is not None:
                return dict(cached)
        with sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            result = vector_integrity.index_coverage(db, expected_identity)
            result['configured_model_identity'] = actual_identity
            return result

    try:
        with sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            result = vector_integrity.index_coverage(db, expected_identity)
            result['configured_model_identity'] = actual_identity
        with _INDEX_COVERAGE_LOCK:
            if len(_INDEX_COVERAGE_CACHE) >= 8:
                _INDEX_COVERAGE_CACHE.clear()
            _INDEX_COVERAGE_CACHE[cache_key] = dict(result)
        return dict(result)
    finally:
        with _INDEX_COVERAGE_LOCK:
            _INDEX_COVERAGE_INFLIGHT.pop(cache_key, None)
            event.set()


@app.get("/api/health")
async def health_check():
    requires_mlx = _requires_mlx_model()
    installed_digest = None
    try:
        from backend.config import DB_PATH
        db_path = Path(DB_PATH)
        if db_path.exists():
            installed_digest = await run_in_threadpool(
                _cached_installed_digest, db_path, _db_file_signature(db_path)
            )
    except Exception:  # nosec B110
        pass

    embed_uses_ollama = (
        os.getenv("EMBED_BACKEND") == "ollama"
        or (installed_digest and installed_digest.startswith("ollama-sha256:"))
        or (sys.platform != "darwin" and os.getenv("EMBED_BACKEND") not in ("native", "mlx"))
    )

    ollama_needed = (not requires_mlx) or embed_uses_ollama or (sys.platform != "darwin")
    ollama_ok = ollama.check_health() if ollama_needed else False
    gpu_status = gpu_coordinator.get_status()
    gpu_busy = bool(gpu_status.get("busy", False))
    mlx_available = TrainedModelClient.available()
    models = [] if (gpu_busy or not ollama_ok) else ollama.list_models()
    runtime = await run_in_threadpool(probe_mlx_runtime) if requires_mlx and sys.platform == "darwin" else None
    model_ready = _inference_model_available(mlx_available, models) and (runtime is None or runtime["ready"])

    names = {m.get("name") for m in models} if models else set()

    # QA readiness
    qa_ready = bool(model_ready and not gpu_busy)

    # Vision readiness
    if requires_mlx and sys.platform == "darwin":
        from backend.native_vision import NativeVisionClient
        vision_ready = bool(NativeVisionClient.available() and not gpu_busy and (runtime is None or runtime["ready"]))
    else:
        vision_ready = bool(OLLAMA_AUX_CHAT_MODEL in names and not gpu_busy)

    # Embedding readiness
    if embed_uses_ollama:
        embedding_ready = bool(ollama_ok and any("bge-m3" in m for m in names) and not gpu_busy)
    elif sys.platform == "darwin":
        from backend.native_embedding import NativeEmbeddingClient
        embedding_ready = bool(NativeEmbeddingClient.available() and not gpu_busy and (runtime is None or runtime["ready"]))
    else:
        embedding_ready = False

    if gpu_busy:
        service_state = "degraded"
        service_message = f"GPU đang bận huấn luyện (PID {gpu_status.get('pid')}) - Suy luận tạm thời bị chặn, web hoạt động bình thường"
        inference_ready = False
    elif not requires_mlx and not ollama_ok:
        service_state = "degraded"
        service_message = "Ollama mất kết nối"
        inference_ready = False
    elif not model_ready:
        service_state = "degraded"
        service_message = (runtime["message"] if runtime and not runtime["ready"] else f"Mô hình MLX {DEFAULT_CHAT_MODEL} chưa khả dụng" if requires_mlx
                           else f"Mô hình Ollama {DEFAULT_CHAT_MODEL} chưa khả dụng")
        inference_ready = False
    else:
        service_state = "healthy"
        service_message = "Môi trường mô hình sẵn sàng. Dùng Kiểm tra mô hình để chạy thử suy luận."
        inference_ready = True

    index_coverage = {
        "total_chunks": 0,
        "compatible_native_chunks": 0,
        "coverage_ratio": 0.0,
        "status": "keyword_only",
        "degraded_fallback": True,
    }
    try:
        from backend.config import DB_PATH
        if DB_PATH.exists():
            index_coverage = await run_in_threadpool(_configured_index_coverage)
    except Exception as exc:
        logger.debug("Failed to calculate index coverage: %s", exc)

    from backend.response_projection import project_public_response
    from backend.runtime_health import inspect_infrastructure_health

    infra_health = project_public_response(await run_in_threadpool(inspect_infrastructure_health))
    return {
        "status": "ok",
        "implementation_revision": "2026-10-05-content-images-literal-timetable",
        "dialogue_revision": "2026-10-03-single-request-context-budget",
        "service_state": service_state,
        "service_message": service_message,
        "web_healthy": True,
        "ollama_connected": ollama_ok,
        "ollama_url": ollama.base_url,
        "mlx_available": mlx_available,
        "inference_ready": inference_ready,
        "runtime": runtime,
        "qa_ready": qa_ready,
        "vision_ready": vision_ready,
        "embedding_ready": embedding_ready,
        "features": {
            "qa": qa_ready,
            "vision": vision_ready,
            "embedding": embedding_ready,
        },
        "index_coverage": index_coverage,
        "gpu": gpu_status,
        "infrastructure": infra_health,
        "admission": dialogue_gate.get_status(),
    }

def _note_foreground_gpu_activity() -> None:
    fn = getattr(gpu_coordinator, "note_foreground_activity", None)
    if callable(fn):
        fn()


STREAM_KEEPALIVE_SECONDS = 15.0


@app.post("/api/model/check")
async def check_local_model():
    """User-operated warm-up of the configured local model; never switches it."""
    _note_foreground_gpu_activity()
    def run_check():
        with acquire_inference(dialogue_gate), gpu_coordinator.acquire_for_inference():
            from backend.model_resolver import is_mlx_model
            if is_mlx_model(DEFAULT_CHAT_MODEL):
                runtime = probe_mlx_runtime(force=True)
                if not runtime["ready"]:
                    return {"ready": False, "model": DEFAULT_CHAT_MODEL, "message": runtime["message"], "code": runtime["code"]}
                client = TrainedModelClient(model_name=DEFAULT_CHAT_MODEL)
                answer = client.chat_complete(
                    [{"role": "user", "content": "Chỉ trả lời: OK"}], max_tokens=16, temperature=0.0,
                )
            else:
                client = ollama
                answer = client.chat_complete(
                    [{"role": "user", "content": "Chỉ trả lời: OK"}], model=DEFAULT_CHAT_MODEL,
                    num_predict=16, temperature=0.0, think=False,
                )
            done_reason = getattr(client, "last_done_reason", None)
            if done_reason != "stop":
                raise RuntimeError(f"Mô hình phản hồi chưa trọn vẹn (done_reason: {done_reason or 'unknown'})")
            clean_answer = str(answer or "")
            clean_answer = re.sub(r"(?is)<\s*(?:think|analysis|reasoning)\b[^>]*>.*?<\s*/\s*(?:think|analysis|reasoning)\s*>", "", clean_answer).strip()
            if not clean_answer or clean_answer.startswith(("❌", "Lỗi từ Ollama", "Lỗi:", "Error:")):
                raise RuntimeError("Empty or failed model response")
            return {"ready": True, "model": DEFAULT_CHAT_MODEL, "code": "inference_verified",
                    "message": "Đã chạy thử mô hình cục bộ thành công. Kết quả này không chứng nhận độ chính xác học thuật."}
    try:
        return await run_in_threadpool(run_check)
    except (DialogueBusyError, GPUBusyError) as exc:
        raise HTTPException(status_code=409, detail=sanitize_error_detail(str(exc)), headers={"Retry-After": "2"}) from exc
    except Exception as exc:
        logger.exception("Local model self-check failed")
        return {"ready": False, "model": DEFAULT_CHAT_MODEL, "code": "inference_failed", "message": runtime_failure_message(exc)}


@app.get("/api/models")
async def get_models():
    from backend.active_registry import active_registry
    from backend.model_resolver import is_9b_model
    from backend.practice_adapter import active_practice_adapter, GROUNDED_REVIEW_PROFILE
    from backend.model_resolver import resolve_mlx_model_dir
    registry_info = active_registry.get_active_info()
    is_mlx = _requires_mlx_model()
    models = [] if is_mlx else (ollama.list_models() if ollama.check_health() else [])
    # Exclude vision auxiliary models from QA list; vision is only for OCR
    qa_models = [
        m for m in models
        if "vl" not in m.get("name", "").lower() and "vision" not in m.get("name", "").lower()
    ]
    if is_mlx:
        practice_adapter = active_practice_adapter(resolve_mlx_model_dir(), profile=GROUNDED_REVIEW_PROFILE)
        if practice_adapter and practice_adapter.get('review_profile') != GROUNDED_REVIEW_PROFILE:
            practice_adapter = None
        active_adapter = None
        model_mode = "unadapted_base"
        model_description = "Qwen3.5 9B (MLX Nền tảng cục bộ - unadapted base)"
    else:
        practice_adapter = None
        active_adapter = None
        model_mode = "unadapted_base"
        model_description = f"{DEFAULT_CHAT_MODEL} (Ollama - unadapted base)"
    return {
        "models": qa_models,
        "default_model": DEFAULT_CHAT_MODEL,
        "default_model_backend": "mlx" if is_mlx else "ollama",
        "availability_check": "local_artifacts",
        "default_model_available": _inference_model_available(TrainedModelClient.available(), models),
        "trained_model": DEFAULT_CHAT_MODEL if (is_mlx and TrainedModelClient.available()) else (TRAINED_MODEL_NAME if TrainedModelClient.available() else None),
        "active_adapter": active_adapter,
        "model_mode": model_mode,
        "model_description": model_description,
        "practice_review_adapter": practice_adapter,
        "practice_review_profile": "grounded_review_v2" if is_mlx else None,
    }

def _build_storage_payload(request: Optional[Request] = None, *, include_items: bool = True) -> Dict[str, Any]:
    """Return storage and src/ watcher policy while hiding host filesystem paths from account/remote callers."""
    watcher_status = src_watcher.get_status() if src_watcher is not None else {
        "enabled": is_src_auto_watch_enabled(),
        "running": False,
        "mode": "off",
        "auto_ocr": False,
        "ocr_runtime_available": None,
        "last_scan_at": None,
        "last_scan_duration_ms": None,
        "counts": {},
        "discovered_count": 0,
        "pending_count": 0,
        "indexed_count": 0,
        "needs_ocr_count": 0,
        "ocr_running_count": 0,
        "captured_pending_review_count": 0,
        "hold_count": 0,
        "needs_update_count": 0,
        "missing_source_count": 0,
        "waiting_gpu_count": 0,
        "vector_pending_count": 0,
        "error_count": 0,
        "ocr_pages_total": 0,
        "ocr_pages_captured": 0,
        "ocr_pages_reviewed": 0,
        "ocr_pages_pending_review": 0,
        "ocr_pages_hold": 0,
        "ocr_pages_error": 0,
        "ocr_pages_remaining": 0,
        "last_error": None,
        "last_error_code": None,
        "items": [],
    }
    if not include_items and isinstance(watcher_status, dict) and "items" in watcher_status:
        watcher_status = {k: v for k, v in watcher_status.items() if k != "items"}
    has_account = getattr(getattr(request, "state", None), "account", None) is not None if request is not None else False
    is_remote = (request is not None and not loopback(request))
    expose_host_paths = not (has_account or is_remote)

    payload: Dict[str, Any] = {
        "persistent": True,
        "local_only": True,
        "auto_watch": bool(watcher_status.get("enabled", False)),
        "auto_ocr": bool(watcher_status.get("auto_ocr", False)),
        "source_scope": "operator_managed_shared_src",
        "uploads_scope": "account_private_isolated",
        "policy": "Tài liệu tải lên được lưu trữ trên máy tính này, được bảo toàn sau khi khởi động lại, không tự động xuất bản hay dùng để huấn luyện mô hình.",
        "shared_source_policy": "Thư mục nguồn dùng chung do người vận hành quản lý; tài liệu tải lên theo tài khoản được lưu tách biệt.",
        "watcher": project_public_response(watcher_status),
    }
    if expose_host_paths:
        payload["sources_dir"] = str(SRC_DIR)
        payload["data_dir"] = str(DATA_DIR)
    return payload


@app.get("/api/storage")
async def get_storage_info(request: Request):
    return await run_in_threadpool(_build_storage_payload, request)


def _collect_status_payload(request: Request, *, summary: bool) -> Dict[str, Any]:
    status = _cached_library_status_summary() if summary else indexer.get_status()
    requires_mlx = _requires_mlx_model()
    ollama_ok = False if requires_mlx else ollama.check_health()
    models = [] if (requires_mlx or not ollama_ok) else ollama.list_models()
    gpu_status = gpu_coordinator.get_status()
    gpu_busy = bool(gpu_status.get("busy", False))
    mlx_available = TrainedModelClient.available()
    runtime = probe_mlx_runtime() if requires_mlx and sys.platform == "darwin" else None
    model_ready = _inference_model_available(mlx_available, models) and (runtime is None or runtime["ready"])

    if gpu_busy:
        service_state = "degraded"
        service_message = f"GPU đang bận huấn luyện (PID {gpu_status.get('pid')}) - Suy luận tạm thời bị chặn, web hoạt động bình thường"
        inference_ready = False
    elif not requires_mlx and not ollama_ok:
        service_state = "degraded"
        service_message = "Ollama mất kết nối"
        inference_ready = False
    elif not model_ready:
        service_state = "degraded"
        service_message = (
            runtime["message"]
            if runtime and not runtime["ready"]
            else f"Mô hình MLX {DEFAULT_CHAT_MODEL} chưa khả dụng"
            if requires_mlx
            else f"Mô hình Ollama {DEFAULT_CHAT_MODEL} chưa khả dụng"
        )
        inference_ready = False
    else:
        service_state = "healthy"
        service_message = "Môi trường mô hình sẵn sàng. Dùng Kiểm tra mô hình để chạy thử suy luận."
        inference_ready = True

    storage_info = _build_storage_payload(request, include_items=not summary)
    if isinstance(status, dict):
        status = dict(status)
        if summary:
            status.pop("documents", None)
        status["discovered_files"] = max(
            int(status.get("registered_documents", status.get("total_documents", 0)) or 0),
            int((storage_info.get("watcher") or {}).get("discovered_count") or 0),
        )

    payload: Dict[str, Any] = {
        "service_state": service_state,
        "service_message": service_message,
        "inference_ready": inference_ready,
        "runtime": runtime,
        "knowledge_base": project_public_response(status),
        "trained_model": {
            "name": DEFAULT_CHAT_MODEL if requires_mlx else TRAINED_MODEL_NAME,
            "available": mlx_available,
        },
        "ollama": {
            "connected": ollama_ok,
            "url": ollama.base_url,
            "models": [m.get("name") for m in models],
        },
        "gpu": gpu_status,
        "storage": storage_info,
        "watcher": storage_info["watcher"],
    }
    if not summary:
        from backend.runtime_health import inspect_infrastructure_health

        payload["infrastructure"] = project_public_response(inspect_infrastructure_health())
        payload["admission"] = dialogue_gate.get_status()
    return payload


@app.get("/api/status")
async def get_index_status(request: Request, summary: bool = Query(False)):
    return await run_in_threadpool(_collect_status_payload, request, summary=summary)


@app.post("/api/index")
async def trigger_indexing(req: IndexRequest):
    allowed, busy_msg = gpu_coordinator.check_inference_allowed()
    if not allowed:
        raise HTTPException(status_code=503, detail=busy_msg)
    def run_index():
        with acquire_inference(dialogue_gate), corpus_writer_lock(indexer.db_path), gpu_coordinator.acquire_for_inference():
            report = indexer.index_all(force=req.force, ocr=req.ocr, embed_model=DEFAULT_EMBED_MODEL)
        if src_watcher is not None:
            src_watcher.sync_after_manual_index()
        return report
    try:
        report = await run_in_threadpool(run_index)
        return {"status": "success", "report": report}
    except DialogueBusyError as e:
        raise HTTPException(status_code=409, detail=sanitize_error_detail(str(e)), headers={"Retry-After": "2"})
    except GPUBusyError as e:
        raise HTTPException(status_code=503, detail=sanitize_error_detail(str(e)))
    except Exception as e:
        logger.exception("Error during indexing")
        raise HTTPException(status_code=500, detail=sanitize_error_detail(runtime_failure_message(e)))

_ACTIVE_CHAT_SESSIONS_GUARD = threading.Lock()
_ACTIVE_CHAT_SESSIONS: Dict[tuple[Optional[str], str], tuple[int, int]] = {}


@contextmanager
def _session_turn_guard(target_session_id: Optional[str]):
    """Enforce non-blocking single-inflight turn ownership per existing session across CPU and GPU paths."""
    if not target_session_id:
        yield
        return
    scoped = private_dir()
    key = (str(scoped) if scoped is not None else None, target_session_id)
    tid = threading.get_ident()
    with _ACTIVE_CHAT_SESSIONS_GUARD:
        owner = _ACTIVE_CHAT_SESSIONS.get(key)
        if owner is not None and owner[0] != tid:
            raise DialogueBusyError(BUSY_TEXT)
        depth = owner[1] + 1 if owner is not None else 1
        _ACTIVE_CHAT_SESSIONS[key] = (tid, depth)
    try:
        yield
    finally:
        with _ACTIVE_CHAT_SESSIONS_GUARD:
            cur = _ACTIVE_CHAT_SESSIONS.get(key)
            if cur is not None and cur[0] == tid:
                if cur[1] <= 1:
                    _ACTIVE_CHAT_SESSIONS.pop(key, None)
                else:
                    _ACTIVE_CHAT_SESSIONS[key] = (tid, cur[1] - 1)


@contextmanager
def _cpu_calc_account_guard():
    """Retain per-account single-inflight exclusion for authenticated CPU-only fast-path turns."""
    if private_dir() is not None:
        with account_dialogue_gate(dialogue_gate).acquire():
            yield
        return
    yield


def _agent_is_unpatched() -> bool:
    return (
        isinstance(agent, PsychologyAgent)
        and type(agent).process_query_sync is PsychologyAgent.process_query_sync
        and type(agent).process_query_stream is PsychologyAgent.process_query_stream
        and "process_query_sync" not in getattr(agent, "__dict__", {})
        and "process_query_stream" not in getattr(agent, "__dict__", {})
        and hasattr(agent, "try_cpu_calc_stream")
    )


def _is_calc_fast_path_candidate(req: ChatRequest, effective_history: Optional[List[Dict[str, Any]]]) -> bool:
    if not _agent_is_unpatched():
        return False
    topics = resolve_enabled_calc_topics(getattr(agent, "calc_topics", None))
    if classify_calc_query(req.query, enabled_topics=topics) is not None:
        return True
    if not req.isolate_context and effective_history:
        short_reply, resolved_q = dialogue_intent(req.query, effective_history)
        if not short_reply and resolved_q and classify_calc_query(resolved_q, enabled_topics=topics) is not None:
            return True
    return False


def _build_replay_payload(existing_turn: Dict[str, Any], *, as_sse: bool = False) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "answer": existing_turn["answer"],
        "citations": existing_turn["citations"],
        "answer_mode": existing_turn["answer_mode"],
        "search_scope": existing_turn["search_scope"],
        "model": existing_turn["model"],
        "session_id": existing_turn["session_id"],
        "turn_id": existing_turn["id"],
        "history_id": existing_turn.get("legacy_id", existing_turn["id"]),
        "turn_index": existing_turn["turn_index"],
        "session_title": existing_turn.get("session_title", ""),
        "cached_replay": True,
    }
    if as_sse:
        payload["type"] = "done"
    return project_chat_payload(payload)


def _resolve_chat_session(req: ChatRequest, source_document_id: Optional[int]):
    target_session_id = req.session_id
    if target_session_id:
        sess = history_store.get_session(target_session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên trò chuyện")
        effective_history = [] if req.isolate_context else history_store.get_session_context(
            target_session_id,
            max_turns=8,
            query=req.query,
            document_id=source_document_id,
            material_id=req.material_id,
        )
        return target_session_id, sess, effective_history, False
    effective_history = [] if req.isolate_context else (req.chat_history or [])
    return None, None, effective_history, bool(req.save_history)


def _find_validated_replay_turn(
    req: ChatRequest,
    *,
    target_session_id: Optional[str],
    source_document_id: Optional[int],
) -> Optional[Dict[str, Any]]:
    if not req.request_id:
        return None
    existing_turn = history_store.get_turn_by_request_id(req.request_id)
    if not existing_turn:
        return None
    if target_session_id and existing_turn["session_id"] != target_session_id:
        raise HTTPException(status_code=409, detail="request_id thuộc một phiên trò chuyện khác")
    if existing_turn["question"] != req.query.strip():
        raise HTTPException(status_code=409, detail="request_id đã tồn tại cho một câu hỏi khác")
    prior_scope = existing_turn.get("search_scope") or {}
    if req.material_id and prior_scope.get("material_id") != req.material_id:
        raise HTTPException(status_code=409, detail="request_id đã thuộc một tài liệu khác")
    if source_document_id and prior_scope.get("document_id") != source_document_id:
        raise HTTPException(status_code=409, detail="request_id đã thuộc một tài liệu khác")
    return existing_turn


def _finalize_sync_chat_response(
    req: ChatRequest,
    res: Dict[str, Any],
    *,
    target_session_id: Optional[str],
    sess: Optional[Dict[str, Any]],
    create_on_completion: bool,
) -> Dict[str, Any]:
    answer = res.get("answer", "")
    is_truncated = res.get("is_truncated", False)
    if req.session_id and sess:
        omitted = max(0, len(sess.get("turns", [])) - 8)
        res.setdefault("context", {})["store_history_turns_omitted"] = omitted

    if (
        answer
        and req.save_history
        and not is_truncated
        and not res.get("error")
        and res.get("response_kind") not in {"generation_failed", "technical_error"}
    ):
        if create_on_completion and not target_session_id:
            new_sess = history_store.create_session()
            target_session_id = new_sess["id"]

        turn_info = history_store.add_turn(
            session_id=target_session_id,
            question=req.query,
            answer=answer,
            citations=project_public_response(res.get("citations", [])),
            model=DEFAULT_CHAT_MODEL,
            request_id=req.request_id,
            answer_mode=req.answer_mode,
            search_scope=project_public_response(res.get("search_scope", {})),
        )
        res["history_id"] = turn_info.get("legacy_id", turn_info["id"])
        res["turn_id"] = turn_info["id"]
        res["session_id"] = target_session_id
        res["turn_index"] = turn_info["turn_index"]
        res["session_title"] = turn_info.get("session_title")

    if target_session_id:
        cur_sess = history_store.get_session(target_session_id)
        if cur_sess and cur_sess.get("turns"):
            res["recent_question"] = cur_sess["turns"][-1]["question"]
            res["recent_source"] = cur_sess["turns"][-1]["citations"][0] if cur_sess["turns"][-1].get("citations") else None

    res["model"] = DEFAULT_CHAT_MODEL
    res["processing_level"] = req.processing_level
    res["resolved_processing_level"] = res.get("resolved_processing_level", req.processing_level)
    res["generation_calls"] = res.get("generation_calls", 1)
    res["check_status"] = res.get("check_status", "not_checked")
    return project_chat_payload(res)


@app.post("/api/chat")
async def chat_sync(req: ChatRequest):
    try:
        return await run_in_threadpool(_chat_sync_locked, req)
    except DialogueBusyError as exc:
        raise HTTPException(status_code=409, detail=sanitize_error_detail(str(exc)), headers={"Retry-After": "2"})


def _chat_sync_locked(req):
    source_page, source_document_id = requested_source_scope(req)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    target_session_id, sess, effective_history, create_on_completion = _resolve_chat_session(
        req, source_document_id
    )

    existing_turn = _find_validated_replay_turn(
        req, target_session_id=target_session_id, source_document_id=source_document_id
    )
    if existing_turn is not None:
        return _build_replay_payload(existing_turn)

    with _session_turn_guard(target_session_id):
        if _is_calc_fast_path_candidate(req, effective_history):
            with _cpu_calc_account_guard():
                replay_now = _find_validated_replay_turn(
                    req, target_session_id=target_session_id, source_document_id=source_document_id
                )
                if replay_now is not None:
                    return _build_replay_payload(replay_now)
                _, cpu_sess, cpu_history, _ = _resolve_chat_session(req, source_document_id)
                cpu_events = agent.try_cpu_calc_stream(
                    query=req.query,
                    chat_history=cpu_history,
                    embed_model=DEFAULT_EMBED_MODEL,
                    top_k=DEFAULT_TOP_K,
                    answer_mode=req.answer_mode,
                    source_document_id=source_document_id,
                    attachment_filename=req.attachment_filename,
                    isolate_context=bool(req.isolate_context),
                    processing_level=req.processing_level,
                    material_id=req.material_id,
                    **({'source_page': source_page} if source_page else {}),
                )
                if cpu_events is not None:
                    res = agent.aggregate_stream_events(
                        cpu_events,
                        source_page=source_page,
                        source_document_id=source_document_id,
                        attachment_filename=req.attachment_filename,
                        answer_mode=req.answer_mode,
                        processing_level=req.processing_level,
                        material_id=req.material_id,
                    )
                    return _finalize_sync_chat_response(
                        req,
                        res,
                        target_session_id=target_session_id,
                        sess=cpu_sess,
                        create_on_completion=create_on_completion,
                    )

        _note_foreground_gpu_activity()
        with acquire_inference(dialogue_gate):
            return _chat_sync(req)


def _chat_sync(req):
    source_page, source_document_id = requested_source_scope(req)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    # 1. Resolve session and context
    target_session_id, sess, effective_history, create_on_completion = _resolve_chat_session(
        req, source_document_id
    )

    # 2. Idempotency replay check
    existing_turn = _find_validated_replay_turn(
        req, target_session_id=target_session_id, source_document_id=source_document_id
    )
    if existing_turn is not None:
        return _build_replay_payload(existing_turn)

    # 3. Check GPU coordinator before creating ANY rows
    allowed, busy_msg = gpu_coordinator.check_inference_allowed()
    if not allowed:
        raise HTTPException(status_code=503, detail=sanitize_error_detail(busy_msg))

    try:
        with gpu_coordinator.acquire_for_inference():
            res = agent.process_query_sync(
                query=req.query,
                chat_history=effective_history,
                model=DEFAULT_CHAT_MODEL,
                embed_model=DEFAULT_EMBED_MODEL,
                top_k=DEFAULT_TOP_K,
                temperature=req.temperature if req.temperature is not None else 0.2,
                answer_mode=req.answer_mode,
                source_document_id=source_document_id,
                attachment_filename=req.attachment_filename,
                isolate_context=bool(req.isolate_context),
                processing_level=req.processing_level,
                material_id=req.material_id,
                **({'source_page':source_page} if source_page else {})
            )
    except GPUBusyError as e:
        raise HTTPException(status_code=503, detail=sanitize_error_detail(str(e)))

    return _finalize_sync_chat_response(
        req,
        res,
        target_session_id=target_session_id,
        sess=sess,
        create_on_completion=create_on_completion,
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    source_page, source_document_id = await run_in_threadpool(requested_source_scope, req)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    # 1. Resolve session and context
    target_session_id, sess, effective_history, create_on_completion = _resolve_chat_session(
        req, source_document_id
    )

    # 2. Idempotency replay check
    existing_turn = _find_validated_replay_turn(
        req, target_session_id=target_session_id, source_document_id=source_document_id
    )
    if existing_turn is not None:
        def replay_generator():
            yield f"data: {json.dumps(_build_replay_payload(existing_turn, as_sse=True), ensure_ascii=False)}\n\n"
        return StreamingResponse(
            replay_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )

    is_calc_candidate = _is_calc_fast_path_candidate(req, effective_history)

    # 3. Check GPU coordinator upfront unless request is eligible for CPU-only calc fast path
    if not is_calc_candidate:
        _note_foreground_gpu_activity()
        allowed, busy_msg = gpu_coordinator.check_inference_allowed()
        if not allowed:
            def busy_generator():
                err_event = {"type": "error", "content": busy_msg, "gpu_busy": True}
                yield f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n"
            return StreamingResponse(
                busy_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no"
                }
            )

    async def event_generator():
        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()
        cancel_event = threading.Event()
        ctx = contextvars.copy_context()

        def _push(item: Any) -> None:
            try:
                loop.call_soon_threadsafe(event_queue.put_nowait, item)
            except RuntimeError:
                pass

        def _stream_worker() -> None:
            nonlocal target_session_id
            answer_parts = []
            citations = []
            search_scope = {}
            failed = False
            turn_committed = False

            def _load_locked_context(*, emit_omitted: bool) -> Optional[tuple[List[Dict[str, Any]], int]]:
                if req.isolate_context:
                    loaded_history = []
                    omitted_count = 0
                elif target_session_id:
                    session_now = history_store.get_session(target_session_id)
                    if not session_now:
                        _push(f"data: {json.dumps({'type': 'error', 'content': 'Phiên đã bị xóa; câu hỏi chưa được xử lý.'}, ensure_ascii=False)}\n\n")
                        return None
                    loaded_history = history_store.get_session_context(
                        target_session_id,
                        max_turns=8,
                        query=req.query,
                        document_id=source_document_id,
                        material_id=req.material_id,
                    )
                    omitted_count = max(0, len(session_now.get("turns", [])) - 8)
                    if omitted_count and emit_omitted:
                        _push(f"data: {json.dumps({'type': 'context', 'history_turns_omitted': omitted_count, 'scope': 'stored_history_window'}, ensure_ascii=False)}\n\n")
                else:
                    loaded_history = req.chat_history or []
                    omitted_count = 0

                if req.request_id:
                    prior = history_store.get_turn_by_request_id(req.request_id)
                    if prior:
                        if prior["question"] != req.query.strip() or (target_session_id and prior["session_id"] != target_session_id):
                            _push(f"data: {json.dumps({'type': 'error', 'content': 'request_id đã thuộc câu hỏi hoặc phiên khác', 'code': 'request_conflict'})}\n\n")
                            return None
                        prior_scope = prior.get("search_scope") or {}
                        if req.material_id and prior_scope.get("material_id") != req.material_id:
                            _push(f"data: {json.dumps({'type': 'error', 'content': 'request_id đã thuộc tài liệu khác', 'code': 'request_conflict'})}\n\n")
                            return None
                        if source_document_id and prior_scope.get("document_id") != source_document_id:
                            _push(f"data: {json.dumps({'type': 'error', 'content': 'request_id đã thuộc tài liệu khác', 'code': 'request_conflict'})}\n\n")
                            return None
                        _push(f"data: {json.dumps(project_chat_payload({'type': 'done', 'answer': prior['answer'], 'citations': prior['citations'], 'answer_mode': prior['answer_mode'], 'search_scope': prior['search_scope'], 'session_id': prior['session_id'], 'turn_id': prior['id'], 'cached_replay': True}), ensure_ascii=False)}\n\n")
                        return None
                return loaded_history, omitted_count

            def _handle_stream_event(event: Dict[str, Any]) -> None:
                nonlocal target_session_id, answer_parts, citations, search_scope, failed, turn_committed
                if event.get("type") in ("token", "crisis"):
                    answer_parts.append(event.get("content", ""))
                elif event.get("type") == "citations":
                    citations = project_public_response(event.get("citations", []))
                elif event.get("type") == "error":
                    failed = True
                    if event.get("clear_citations"):
                        citations = []
                elif event.get("type") == "done":
                    search_scope = project_public_response(event.get("search_scope", search_scope))
                    event.setdefault("answer_mode", req.answer_mode)
                    event.setdefault("processing_level", req.processing_level)
                    if event.get("replace_answer") is not None:
                        answer_parts = [event["replace_answer"]]
                    elif not answer_parts and isinstance(event.get("answer"), str):
                        answer_parts = [event["answer"]]
                    if isinstance(event.get("citations"), list):
                        citations = project_public_response(event.get("citations", []))

                    is_truncated = event.get("is_truncated", False)
                    if (
                        req.save_history
                        and answer_parts
                        and not failed
                        and not is_truncated
                        and not turn_committed
                        and event.get("response_kind") not in {"generation_failed", "technical_error"}
                    ):
                        turn_committed = True
                        if create_on_completion and not target_session_id:
                            new_sess = history_store.create_session()
                            target_session_id = new_sess["id"]

                        turn_info = history_store.add_turn(
                            session_id=target_session_id,
                            question=req.query,
                            answer="".join(answer_parts),
                            citations=project_public_response(citations),
                            model=DEFAULT_CHAT_MODEL,
                            request_id=req.request_id,
                            answer_mode=req.answer_mode,
                            search_scope=project_public_response(search_scope),
                        )
                        event["history_id"] = turn_info.get("legacy_id", turn_info["id"])
                        event["turn_id"] = turn_info["id"]
                        event["session_id"] = target_session_id
                        event["turn_index"] = turn_info["turn_index"]
                        event["session_title"] = turn_info.get("session_title")

                    if target_session_id:
                        cur_s = history_store.get_session(target_session_id)
                        if cur_s and cur_s.get("turns"):
                            event["recent_question"] = cur_s["turns"][-1]["question"]
                            event["recent_source"] = cur_s["turns"][-1]["citations"][0] if cur_s["turns"][-1].get("citations") else None
                _push(f"data: {json.dumps(project_chat_payload(event), ensure_ascii=False)}\n\n")

            try:
                if cancel_event.is_set():
                    return
                with _session_turn_guard(target_session_id):
                    if is_calc_candidate and not cancel_event.is_set():
                        with _cpu_calc_account_guard():
                            loaded = _load_locked_context(emit_omitted=False)
                            if loaded is None:
                                return
                            cpu_history, cpu_omitted = loaded
                            cpu_events = agent.try_cpu_calc_stream(
                                query=req.query,
                                chat_history=cpu_history,
                                embed_model=DEFAULT_EMBED_MODEL,
                                top_k=DEFAULT_TOP_K,
                                answer_mode=req.answer_mode,
                                source_document_id=source_document_id,
                                attachment_filename=req.attachment_filename,
                                isolate_context=bool(req.isolate_context),
                                processing_level=req.processing_level,
                                material_id=req.material_id,
                                **({'source_page': source_page} if source_page else {}),
                            )
                            if cpu_events is not None:
                                if cpu_omitted:
                                    _push(f"data: {json.dumps({'type': 'context', 'history_turns_omitted': cpu_omitted, 'scope': 'stored_history_window'}, ensure_ascii=False)}\n\n")
                                for ev in cpu_events:
                                    if cancel_event.is_set():
                                        break
                                    _handle_stream_event(ev)
                                return

                    if cancel_event.is_set():
                        return
                    _note_foreground_gpu_activity()
                    allowed_gpu, busy_gpu_msg = gpu_coordinator.check_inference_allowed()
                    if not allowed_gpu:
                        _push(f"data: {json.dumps({'type': 'error', 'content': busy_gpu_msg, 'gpu_busy': True}, ensure_ascii=False)}\n\n")
                        return

                    with acquire_inference(dialogue_gate), gpu_coordinator.acquire_for_inference():
                        loaded = _load_locked_context(emit_omitted=True)
                        if loaded is None:
                            return
                        effective_history_locked, _ = loaded
                        for event in agent.process_query_stream(
                            query=req.query,
                            chat_history=effective_history_locked,
                            model=DEFAULT_CHAT_MODEL,
                            embed_model=DEFAULT_EMBED_MODEL,
                            top_k=DEFAULT_TOP_K,
                            temperature=req.temperature if req.temperature is not None else 0.2,
                            answer_mode=req.answer_mode,
                            source_document_id=source_document_id,
                            attachment_filename=req.attachment_filename,
                            isolate_context=bool(req.isolate_context),
                            processing_level=req.processing_level,
                            material_id=req.material_id,
                            **({'source_page': source_page} if source_page else {})
                        ):
                            if cancel_event.is_set():
                                break
                            _handle_stream_event(event)
            except DialogueBusyError as e:
                _push(f"data: {json.dumps({'type': 'error', 'content': sanitize_error_detail(str(e)), 'code': 'dialogue_busy', 'retryable': True}, ensure_ascii=False)}\n\n")
            except GPUBusyError as e:
                err_event = {"type": "error", "content": sanitize_error_detail(str(e)), "gpu_busy": True}
                _push(f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n")
            except Exception as e:
                logger.exception("Stream error")
                err_event = {"type": "error", "content": sanitize_error_detail(runtime_failure_message(e))}
                _push(f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n")
            finally:
                _push(sentinel)

        worker = threading.Thread(target=ctx.run, args=(_stream_worker,), name="chat-stream-worker", daemon=True)
        worker.start()
        keepalive_interval = max(0.01, float(STREAM_KEEPALIVE_SECONDS))
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(event_queue.get(), timeout=keepalive_interval)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if chunk is sentinel:
                    break
                yield chunk
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
