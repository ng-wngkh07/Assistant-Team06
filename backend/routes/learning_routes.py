"""Practice & Topic-Based Learning API Routes (Single Responsibility Module)."""

import asyncio
import inspect
import json
import logging
import re
from contextlib import closing
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from backend.account_services import AccountService
from backend.dialogue import DialogueBusyError, acquire_inference
from backend.exercise_pdf import generate_exercise_worksheet_pdf
from backend.exercise_results import ExerciseResultStore
from backend.gpu_lock import GPUBusyError
from backend.input_policy import BIDI_OVERRIDES, validate_topic_input
from backend.practice import PracticeGenerationError, PracticeSessionNotFound
from backend.response_projection import project_public_response, sanitize_error_detail
from backend.runtime_health import runtime_failure_message

logger = logging.getLogger("psychology_agent")

router = APIRouter()
_exercise_results = AccountService(ExerciseResultStore(), ExerciseResultStore)


def _bank_refresh_kwargs(target_fn: Any, refresh: bool) -> dict[str, Any]:
    """Forward reuse_verified_bank=False only when explicitly refreshing a compatible callee."""
    if not refresh:
        return {}
    try:
        params = inspect.signature(target_fn).parameters
    except (TypeError, ValueError):
        return {}
    if "reuse_verified_bank" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return {"reuse_verified_bank": False}
    return {}


def _on_progress_kwargs(target_fn: Any, callback: Any) -> dict[str, Any]:
    """Forward on_progress only when accepted by the target callable signature."""
    if callback is None:
        return {}
    try:
        params = inspect.signature(target_fn).parameters
    except (TypeError, ValueError):
        return {}
    if "on_progress" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return {"on_progress": callback}
    return {}


def _signature_accepted_kwargs(target_fn: Any, **kwargs: Any) -> dict[str, Any]:
    """Forward non-None optional kwargs only when the target callable accepts them."""
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    if not filtered:
        return {}
    try:
        params = inspect.signature(target_fn).parameters
    except (TypeError, ValueError):
        return {}
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw:
        return filtered
    return {k: v for k, v in filtered.items() if k in params}


def _validate_optional_topic_value(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, str) and not v.strip():
        if any(0xD800 <= ord(c) <= 0xDFFF or ord(c) < 32 and ord(c) not in (9, 10, 13) or ord(c) == 127 or c in BIDI_OVERRIDES for c in v):
            return validate_topic_input(v)
        return None
    return validate_topic_input(v)


def _map_learning_http_error(
    exc: Exception,
    *,
    context_label: str,
    fallback_detail: str | None = None,
) -> tuple[int, str, dict[str, str]]:
    """Map practice/learning route exceptions to (status, sanitized_detail, headers)."""
    if isinstance(exc, DialogueBusyError):
        return (409, sanitize_error_detail(str(exc)), {"Retry-After": "2"})
    if isinstance(exc, GPUBusyError):
        return (503, sanitize_error_detail(str(exc)), {"Retry-After": "2"})
    if isinstance(exc, PracticeGenerationError):
        return (422, sanitize_error_detail(str(exc)), {})
    logger.exception(context_label)
    detail = fallback_detail if fallback_detail is not None else sanitize_error_detail(runtime_failure_message(exc))
    return (502, detail, {})


def _raise_learning_http_error(exc: Exception, *, context_label: str, fallback_detail: str | None = None) -> None:
    """Map practice/learning route exceptions cleanly with sanitized error details."""
    status_code, detail, headers = _map_learning_http_error(
        exc,
        context_label=context_label,
        fallback_detail=fallback_detail,
    )
    raise HTTPException(
        status_code=status_code,
        detail=detail,
        headers=headers or None,
    ) from exc


class PracticeGenerateRequest(BaseModel):
    source_document_id: int = Field(ge=1)
    source_page_num: int = Field(ge=1)
    source_chunk_id: Optional[int] = Field(default=None, ge=1)
    count: int = Field(default=3, ge=1, le=5)
    topic: Optional[str] = None
    difficulty: Optional[Literal["easy", "medium", "hard"]] = None
    processing_level: Optional[str] = "careful"
    refresh: bool = False

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_topic_value(v)


class PracticeAnswerRequest(BaseModel):
    practice_id: str = Field(min_length=16, max_length=64)
    question_id: str = Field(min_length=2, max_length=16)
    answer: Optional[Literal["A", "B", "C", "D"]] = None


class LearningGenerateRequest(BaseModel):
    topic: str
    count: int = Field(default=3, ge=1, le=10, strict=True)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    purpose: Literal["practice", "review"] = "practice"
    weak_topics: Optional[list[str]] = None
    model: Optional[str] = None
    processing_level: Optional[str] = "careful"
    refresh: bool = False
    source_document_id: Optional[int] = Field(default=None, ge=1)
    source_page_num: Optional[int] = Field(default=None, ge=1)
    source_chunk_id: Optional[int] = Field(default=None, ge=1)

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, v: str) -> str:
        return validate_topic_input(v)

    @field_validator("weak_topics")
    @classmethod
    def validate_weak_topics(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v is not None:
            if len(v) > 20:
                raise ValueError("Danh sách chủ đề còn yếu tối đa 20 mục.")
            return [validate_topic_input(item) for item in v]
        return v

    @model_validator(mode="after")
    def validate_source_scope(self) -> "LearningGenerateRequest":
        if (self.source_page_num is not None or self.source_chunk_id is not None) and self.source_document_id is None:
            raise ValueError("Cần chọn source_document_id khi chỉ định trang hoặc đoạn nguồn.")
        return self


class LearningExercisesRequest(BaseModel):
    topic: str
    limit: int = Field(default=10, ge=1, le=20)
    solve_missing: bool = False
    include_result_id: bool = False
    model: Optional[str] = None
    processing_level: Optional[str] = "careful"

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, v: str) -> str:
        return validate_topic_input(v)


class LearningFlashcardsRequest(BaseModel):
    topic: str
    count: int = Field(default=5, ge=1, le=15, strict=True)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    model: Optional[str] = None

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, v: str) -> str:
        return validate_topic_input(v)


@router.post("/api/practice/generate")
async def generate_practice(req: PracticeGenerateRequest):
    from backend import server as _srv
    from backend.routes.document_routes import _require_fresh_document
    document = await run_in_threadpool(
        _require_fresh_document,
        _srv.document_lookup,
        doc_id=req.source_document_id,
        default_404="Không tìm thấy trang nguồn đã chọn.",
        conflict_on_missing=True,
    )
    if req.source_page_num > document["total_pages"]:
        raise HTTPException(status_code=404, detail="Không tìm thấy trang nguồn đã chọn.")

    def run_generation():
        with acquire_inference(_srv.dialogue_gate), _srv.gpu_coordinator.acquire_for_inference():
            return _srv.practice_service.generate(
                doc_id=req.source_document_id,
                page_num=req.source_page_num,
                count=req.count,
                model=_srv.DEFAULT_CHAT_MODEL,
                source_chunk_id=req.source_chunk_id,
                **_bank_refresh_kwargs(_srv.practice_service.generate, req.refresh),
                **_signature_accepted_kwargs(
                    _srv.practice_service.generate,
                    topic=req.topic,
                    difficulty=req.difficulty,
                ),
            )

    try:
        return project_public_response(await run_in_threadpool(run_generation))
    except Exception as exc:
        _raise_learning_http_error(exc, context_label="Không tạo được bộ câu hỏi luyện tập")


@router.get("/api/practice/examples")
async def list_practice_examples(
    document_id: int = Query(..., ge=1),
    page_from: int = Query(1, ge=1),
    page_to: Optional[int] = Query(None, ge=1),
    topic: str = Query("", max_length=120),
    limit: int = Query(20, ge=1, le=50),
):
    from backend import server as _srv
    from backend.routes.document_routes import _require_fresh_document
    document = await run_in_threadpool(
        _require_fresh_document,
        _srv.document_lookup,
        doc_id=document_id,
        default_404="Không tìm thấy tài liệu.",
        conflict_on_missing=True,
    )
    final_page = page_to or document["total_pages"]
    if page_from > final_page or final_page > document["total_pages"]:
        raise HTTPException(status_code=422, detail="Khoảng trang không hợp lệ với tài liệu đã chọn.")
    try:
        items = await run_in_threadpool(
            _srv.practice_service.list_example_exercises,
            document_id,
            page_from,
            final_page,
            topic.strip(),
            limit,
        )
    except PracticeGenerationError as exc:
        raise HTTPException(status_code=422, detail=sanitize_error_detail(str(exc)))
    return project_public_response({
        "items": items,
        "origin": "source_document",
        "document": document,
        "page_from": page_from,
        "page_to": final_page,
    })


@router.post("/api/practice/answer")
async def answer_practice(req: PracticeAnswerRequest):
    from backend import server as _srv
    try:
        return project_public_response(
            _srv.practice_service.answer(req.practice_id, req.question_id, req.answer)
        )
    except PracticeSessionNotFound as exc:
        raise HTTPException(status_code=404, detail=sanitize_error_detail(str(exc)))


@router.get("/api/practice/session/{practice_id}")
async def get_practice_session_endpoint(practice_id: str):
    from backend import server as _srv
    try:
        return project_public_response(
            await run_in_threadpool(_srv.practice_service.get_session, practice_id)
        )
    except PracticeSessionNotFound as exc:
        raise HTTPException(status_code=404, detail=sanitize_error_detail(str(exc)))



@router.get("/api/learning/topics")
async def get_learning_topics():
    from backend import server as _srv
    return project_public_response(await run_in_threadpool(_srv.learning_service.topics))


async def _validate_learning_source_scope(req: LearningGenerateRequest) -> None:
    if req.source_document_id is None:
        return
    from backend import server as _srv
    from backend.routes.document_routes import _require_fresh_document

    document = await run_in_threadpool(
        _require_fresh_document,
        _srv.document_lookup,
        doc_id=req.source_document_id,
        default_404="Không tìm thấy trang nguồn đã chọn.",
        conflict_on_missing=True,
    )
    if req.source_page_num is not None and req.source_page_num > document["total_pages"]:
        raise HTTPException(status_code=404, detail="Không tìm thấy trang nguồn đã chọn.")


@router.post("/api/learning/generate")
async def generate_learning(req: LearningGenerateRequest):
    from backend import server as _srv
    await _validate_learning_source_scope(req)

    def run_generation():
        with acquire_inference(_srv.dialogue_gate), _srv.gpu_coordinator.acquire_for_inference():
            return _srv.learning_service.generate(
                topic=req.topic,
                count=req.count,
                difficulty=req.difficulty,
                purpose=req.purpose,
                weak_topics=req.weak_topics,
                model=_srv.DEFAULT_CHAT_MODEL,
                **_bank_refresh_kwargs(_srv.learning_service.generate, req.refresh),
                **_signature_accepted_kwargs(
                    _srv.learning_service.generate,
                    source_document_id=req.source_document_id,
                    source_page_num=req.source_page_num,
                    source_chunk_id=req.source_chunk_id,
                ),
            )

    try:
        return project_public_response(await run_in_threadpool(run_generation))
    except Exception as exc:
        _raise_learning_http_error(exc, context_label="Không tạo được bộ câu hỏi theo chủ đề")


@router.post("/api/learning/generate/stream")
async def generate_learning_stream(req: LearningGenerateRequest):
    from backend import server as _srv
    await _validate_learning_source_scope(req)

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        closed = False

        def _push(frame: Optional[str]) -> None:
            if closed or loop.is_closed():
                return
            try:
                loop.call_soon_threadsafe(queue.put_nowait, frame)
            except RuntimeError:
                pass

        def on_progress(payload: dict[str, Any]) -> None:
            event = project_public_response({"type": "progress", **payload})
            _push(f"data: {json.dumps(event, ensure_ascii=False)}\n\n")

        def run_generation() -> None:
            try:
                with acquire_inference(_srv.dialogue_gate), _srv.gpu_coordinator.acquire_for_inference():
                    result = _srv.learning_service.generate(
                        topic=req.topic,
                        count=req.count,
                        difficulty=req.difficulty,
                        purpose=req.purpose,
                        weak_topics=req.weak_topics,
                        model=_srv.DEFAULT_CHAT_MODEL,
                        **_bank_refresh_kwargs(_srv.learning_service.generate, req.refresh),
                        **_on_progress_kwargs(_srv.learning_service.generate, on_progress),
                        **_signature_accepted_kwargs(
                            _srv.learning_service.generate,
                            source_document_id=req.source_document_id,
                            source_page_num=req.source_page_num,
                            source_chunk_id=req.source_chunk_id,
                        ),
                    )
                complete_event = {
                    "type": "complete",
                    "session": project_public_response(result),
                }
                _push(f"data: {json.dumps(complete_event, ensure_ascii=False)}\n\n")
            except Exception as exc:
                status_code, detail, _ = _map_learning_http_error(
                    exc,
                    context_label="Không tạo được bộ câu hỏi theo chủ đề",
                )
                err_event = {"type": "error", "status": status_code, "detail": detail}
                _push(f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n")
            finally:
                _push(None)

        worker = asyncio.create_task(run_in_threadpool(run_generation))
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if chunk is None:
                    break
                yield chunk
            await worker
        finally:
            closed = True

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/learning/exercises")
async def list_learning_exercises(req: LearningExercisesRequest):
    from backend import server as _srv

    def run_exercises():
        if req.solve_missing:
            with acquire_inference(_srv.dialogue_gate), _srv.gpu_coordinator.acquire_for_inference():
                return _srv.learning_service.exercises(
                    topic=req.topic,
                    limit=req.limit,
                    solve_missing=req.solve_missing,
                    model=_srv.DEFAULT_CHAT_MODEL,
                )
        return _srv.learning_service.exercises(
            topic=req.topic,
            limit=req.limit,
            solve_missing=req.solve_missing,
            model=_srv.DEFAULT_CHAT_MODEL,
        )

    def run_exportable_search():
        lookup = _srv.document_lookup
        # Detect a reindex that committed while the ordered results were being collected.
        with closing(lookup.connect()) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            result = project_public_response(run_exercises())
            items = result.get("items")
            if items:
                result_id = _exercise_results.save(req.topic, items, lookup)
                if result_id is None or version != db.execute("PRAGMA data_version").fetchone()[0]:
                    raise HTTPException(status_code=409, detail="Tài liệu nguồn đã thay đổi. Hãy tìm lại bài tập.")
                result["result_id"] = result_id
            return result

    try:
        if req.include_result_id:
            return await run_in_threadpool(run_exportable_search)
        return project_public_response(await run_in_threadpool(run_exercises))
    except HTTPException:
        raise
    except Exception as exc:
        _raise_learning_http_error(
            exc,
            context_label="Không trích xuất được bài tập theo chủ đề",
            fallback_detail="Không trích xuất được bài tập lúc này. Hãy thử lại sau.",
        )


@router.post("/api/learning/flashcards")
async def generate_topic_flashcards(req: LearningFlashcardsRequest):
    from backend import server as _srv

    try:
        record = await run_in_threadpool(
            _srv.learning_service.flashcards,
            topic=req.topic,
            count=req.count,
            difficulty=req.difficulty,
            model=req.model or _srv.DEFAULT_CHAT_MODEL,
            material_manager=_srv.study_material_manager,
        )
        return project_public_response(record)
    except Exception as exc:
        _raise_learning_http_error(
            exc,
            context_label="Không tạo được flashcard theo chủ đề",
            fallback_detail="Không tạo được flashcard cho chủ đề này.",
        )


class LearningExportPdfRequest(BaseModel):
    topic: str = Field(default="Chủ đề luyện tập", max_length=160)
    course: str = Field(default="", max_length=160)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    practice_id: Optional[str] = Field(default=None, max_length=64)
    material_id: Optional[str] = Field(default=None, max_length=64)
    result_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    questions: Optional[list[dict[str, Any]]] = None

    @model_validator(mode="after")
    def validate_result_selector(self) -> "LearningExportPdfRequest":
        if self.result_id is not None and (self.practice_id or self.material_id):
            raise ValueError("Chỉ chọn một nguồn bài tập để xuất PDF.")
        return self


def _safe_pdf_filename(topic: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", topic.strip().lower()).strip("-")
    if not slug:
        slug = "chude"
    return f"arym-bai-tap-{slug[:40]}.pdf"


@router.get("/api/learning/export-pdf/{practice_id}")
async def export_practice_session_pdf(
    practice_id: str,
    topic: str = Query("Chủ đề luyện tập", max_length=160),
    course: str = Query("", max_length=160),
    difficulty: str = Query("medium", max_length=20),
):
    from backend import server as _srv
    try:
        questions = _srv.practice_service.get_session_questions_with_answers(practice_id)
    except PracticeSessionNotFound as exc:
        raise HTTPException(status_code=404, detail=sanitize_error_detail(str(exc), fallback="Phiên luyện tập không tồn tại."))
    try:
        pdf_bytes = await run_in_threadpool(
            generate_exercise_worksheet_pdf,
            topic=topic,
            course=course,
            difficulty=difficulty,
            questions=questions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=sanitize_error_detail(str(exc)))
    filename = _safe_pdf_filename(topic)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@router.post("/api/learning/export-pdf")
async def export_topic_exercises_pdf(req: LearningExportPdfRequest):
    from backend import server as _srv

    questions: list[dict[str, Any]] = []
    topic = req.topic
    if req.result_id is not None:
        result = _exercise_results.get(req.result_id)
        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Kết quả tìm bài tập không còn khả dụng. Hãy tìm lại bài tập rồi xuất PDF.",
            )
        for doc_id, revision in result.source_revisions.items():
            status = await run_in_threadpool(
                _srv.document_lookup.inspect_document_status, doc_id=doc_id, include_revision=True,
            )
            if status.get("revision") != revision:
                raise HTTPException(
                    status_code=409,
                    detail="Tài liệu nguồn đã thay đổi. Hãy tìm lại bài tập rồi xuất PDF.",
                )
        topic = result.topic
        questions = result.items
    elif req.practice_id:
        try:
            questions = _srv.practice_service.get_session_questions_with_answers(req.practice_id)
        except PracticeSessionNotFound:
            raise HTTPException(status_code=404, detail="Phiên luyện tập không tồn tại.")
    elif req.material_id:
        mat = _srv.study_material_manager.get_material(req.material_id)
        if not mat:
            raise HTTPException(status_code=404, detail="Bộ học liệu không tồn tại.")
        mat_title = mat.get("clean_title") or mat.get("filename") or req.topic or "Tài liệu học tập"
        for item in mat.get("quiz") or []:
            if not isinstance(item, dict):
                continue
            q_text = str(item.get("question") or item.get("text") or "").strip()
            if not q_text:
                continue
            ans = item.get("answer") or item.get("correct_answer") or ""
            questions.append(
                {
                    "question": q_text,
                    "source_context": item.get("source_context") or "",
                    "choices": item.get("choices") or [],
                    "answer": ans,
                    "answer_status": item.get("answer_status") or ("source_document" if item.get("evidence_quote") else None),
                    "answer_source": item.get("answer_source"),
                    "explanation": item.get("explanation") or item.get("solution") or "",
                    "source": {
                        "title": mat_title,
                        "page_num": item.get("page_num") or 1,
                        "snippet": item.get("evidence_quote") or item.get("snippet") or "",
                    },
                }
            )
    else:
        clean_topic = validate_topic_input(req.topic)
        ex_res = await run_in_threadpool(
            _srv.learning_service.exercises,
            topic=clean_topic,
            limit=6,
            solve_missing=False,
            model=_srv.DEFAULT_CHAT_MODEL,
        )
        items = ex_res.get("items") or ex_res.get("exercises") or []
        for idx, item in enumerate(items, start=1):
            q_text = str(item.get("question") or item.get("text") or "").strip()
            if not q_text:
                continue
            src = item.get("source") if isinstance(item.get("source"), dict) else {}
            src_title = src.get("title") or item.get("title") or item.get("book_title") or item.get("filename") or "Tài liệu học tập"
            page_num = src.get("page_num") or item.get("page_num") or 1
            snippet = src.get("snippet") or item.get("snippet") or (item.get("text") or "")[:360]
            ans = item.get("answer")
            ans_status = item.get("answer_status")
            ans_source = item.get("answer_source")
            choices = item.get("choices") or []
            questions.append(
                {
                    "question": q_text,
                    "source_context": item.get("source_context") or src.get("source_context") or "",
                    "choices": choices,
                    "answer": ans,
                    "answer_status": ans_status,
                    "answer_source": ans_source,
                    "explanation": item.get("explanation") or item.get("solution") or "",
                    "source": {
                        "title": src_title,
                        "page_num": page_num,
                        "snippet": snippet,
                    },
                }
            )

    if not questions:
        raise HTTPException(
            status_code=422,
            detail="Chưa tìm thấy câu hỏi hoặc bài tập phù hợp cho chủ đề này để xuất PDF.",
        )

    pdf_bytes = await run_in_threadpool(
        generate_exercise_worksheet_pdf,
        topic=topic,
        course=req.course,
        difficulty=req.difficulty,
        questions=questions,
    )
    filename = _safe_pdf_filename(topic)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
