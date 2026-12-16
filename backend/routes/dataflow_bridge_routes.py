"""DataFlow Assistant <-> Study Agent Local Bridge API Routes.

1) PDF & OCR Extraction Bridge: turns local PDF/scanned image uploads into canonical CSV
   tables using Study Agent's PDFExtractor / VisionOCRManager without mutating SRC_DIR.
2) Private Enrichment Bridge: stores cleaned DataFlow datasets in an isolated
   data/private_enrichment/ store (visibility='private_enrichment', citable=False).
"""

from __future__ import annotations

import base64
import csv
import io
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.gpu_lock import IndexingCancelledError
from backend.pdf_extractor import PDFExtractor
from backend.private_enrichment import (
    get_private_enrichment_stats,
    ingest_dataflow_enrichment,
)
from backend.response_projection import project_public_response, sanitize_error_detail

router = APIRouter(prefix="/api/dataflow")

ALLOWED_DOC_EXTENSIONS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp"})
MAX_BRIDGE_FILE_BYTES = 25 * 1024 * 1024


class ExtractDocumentJsonRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)
    use_ocr: bool = True
    force_ocr: bool = False
    max_pages: int = Field(default=30, ge=1, le=200)


class PrivateEnrichmentRequest(BaseModel):
    title: str = Field(default="DataFlow Dataset", max_length=200)
    columns: List[str] = Field(default_factory=list, max_length=120)
    sample_rows: List[Dict[str, Any]] = Field(default_factory=list, max_length=250)
    summary_text: str = Field(default="", max_length=4000)
    dataset_fingerprint: str = Field(default="", max_length=256)
    row_count: Optional[int] = Field(default=None, ge=0)


def _safe_filename(raw_name: str) -> Tuple[str, str]:
    cleaned = Path(raw_name or "document.pdf").name.replace("\x00", "").strip()
    if not cleaned:
        cleaned = "document.pdf"
    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng không hỗ trợ cho PDF/OCR bridge: {ext or '(không rõ)'}",
        )
    return cleaned, ext


def _try_parse_delimited_table(lines: List[str]) -> Optional[Tuple[List[str], List[List[str]]]]:
    """Detect whether extracted text lines already form a consistent tabular block."""
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if len(non_empty) < 2:
        return None

    for delim in ("\t", "|", ";", ","):
        split_rows: List[List[str]] = []
        for ln in non_empty[:2000]:
            if delim == "|":
                parts = [c.strip() for c in ln.strip("|").split("|")]
            elif delim == ",":
                try:
                    parts = [c.strip() for c in next(csv.reader([ln]))]
                except Exception:
                    parts = [c.strip() for c in ln.split(delim)]
            else:
                parts = [c.strip() for c in ln.split(delim)]
            if len(parts) >= 2:
                split_rows.append(parts)
        if len(split_rows) >= 2 and len(split_rows) >= int(len(non_empty[:2000]) * 0.65):
            col_counts = [len(r) for r in split_rows]
            target_cols = max(set(col_counts), key=col_counts.count)
            if target_cols >= 2 and col_counts.count(target_cols) >= max(2, int(len(split_rows) * 0.7)):
                aligned = [
                    (r + [""] * target_cols)[:target_cols]
                    for r in split_rows
                    if abs(len(r) - target_cols) <= 1
                ]
                if len(aligned) >= 2:
                    raw_headers = aligned[0]
                    headers = [h if h else f"col_{i + 1}" for i, h in enumerate(raw_headers)]
                    # Avoid accidental Markdown separator rows like --- | ---
                    data_rows = [
                        r for r in aligned[1:] if not all(re.fullmatch(r"[-:=]+", c or "") for c in r)
                    ]
                    if data_rows:
                        return headers, data_rows
    return None


def _extraction_to_csv_table(extraction: Any) -> Tuple[List[str], List[Dict[str, Any]], str]:
    """Convert PDFExtractionResult pages into canonical columns, dict rows, and RFC-4180 CSV."""
    pages = getattr(extraction, "extracted_pages", None) or []
    backend_used = getattr(extraction, "ocr_backend_used", None) or "text_layer"
    needs_review = bool(getattr(extraction, "needs_review", False))

    all_lines: List[str] = []
    structured_records: List[Tuple[int, int, str]] = []
    for page in pages:
        page_num = int(page.get("page_num") or 1)
        page_text = str(page.get("text") or "")
        line_no = 0
        for raw_ln in page_text.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            line_no += 1
            all_lines.append(ln)
            structured_records.append((page_num, line_no, ln))

    parsed = _try_parse_delimited_table(all_lines)
    if parsed is not None:
        headers, data_rows = parsed
        dict_rows: List[Dict[str, Any]] = []
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(headers)
        for row in data_rows:
            writer.writerow(row)
            dict_rows.append({headers[i]: row[i] for i in range(len(headers))})
        return headers, dict_rows, buf.getvalue()

    headers = ["page", "line_no", "content", "ocr_backend", "needs_review"]
    dict_rows = []
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for page_num, line_no, text_ln in structured_records:
        flag = "true" if needs_review else "false"
        writer.writerow([page_num, line_no, text_ln, backend_used, flag])
        dict_rows.append(
            {
                "page": page_num,
                "line_no": line_no,
                "content": text_ln,
                "ocr_backend": backend_used,
                "needs_review": flag,
            }
        )
    return headers, dict_rows, buf.getvalue()


@router.get("/health")
async def dataflow_bridge_health():
    return project_public_response(
        {
            "ok": True,
            "service": "study-agent",
            "ocr_available": PDFExtractor.ocr_available(),
            "private_enrichment": get_private_enrichment_stats(),
        }
    )


@router.post("/extract-document")
async def extract_document_for_dataflow(request: Request):
    """Extract PDF or scanned image into tabular CSV + rows via Study Agent OCR."""
    content_type = (request.headers.get("content-type") or "").lower()
    use_ocr = True
    force_ocr = False
    max_pages = 30
    safe_name = "document.pdf"
    raw_bytes: bytes

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Thiếu file tải lên để trích xuất PDF/OCR")
        safe_name, _ext = _safe_filename(getattr(upload, "filename", "document.pdf") or "document.pdf")
        raw_bytes = await upload.read()
        use_ocr = str(form.get("use_ocr", "true")).lower() not in {"0", "false", "no"}
        force_ocr = str(form.get("force_ocr", "false")).lower() in {"1", "true", "yes"}
    else:
        try:
            body_raw = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="JSON yêu cầu không hợp lệ") from exc
        req = ExtractDocumentJsonRequest.model_validate(body_raw)
        safe_name, _ext = _safe_filename(req.filename)
        try:
            raw_bytes = base64.b64decode(req.content_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Dữ liệu base64 không hợp lệ") from exc
        use_ocr = req.use_ocr
        force_ocr = req.force_ocr
        max_pages = req.max_pages

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp rỗng không có nội dung để trích xuất")
    if len(raw_bytes) > MAX_BRIDGE_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Tệp vượt quá giới hạn 25 MiB cho PDF/OCR bridge")

    try:
        with tempfile.TemporaryDirectory(prefix="study_df_bridge_") as tmpdir:
            temp_path = Path(tmpdir) / safe_name
            temp_path.write_bytes(raw_bytes)
            extraction = PDFExtractor.extract_file(
                temp_path,
                ocr=use_ocr,
                force_ocr=force_ocr,
                rel_path=safe_name,
                max_pages=max_pages,
            )
    except IndexingCancelledError as exc:
        raise HTTPException(status_code=409, detail=sanitize_error_detail(str(exc))) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=sanitize_error_detail(str(exc))) from exc

    if getattr(extraction, "error_message", None) and not getattr(extraction, "extracted_pages", None):
        raise HTTPException(
            status_code=422,
            detail=sanitize_error_detail(extraction.error_message),
        )

    columns, rows, csv_text = _extraction_to_csv_table(extraction)
    return project_public_response(
        {
            "ok": True,
            "filename": safe_name,
            "doc_type": getattr(extraction, "doc_type", "pdf"),
            "total_pages": int(getattr(extraction, "total_pages", 0) or 0),
            "ocr_pages": int(getattr(extraction, "ocr_pages", 0) or 0),
            "ocr_backend_used": getattr(extraction, "ocr_backend_used", None),
            "needs_review": bool(getattr(extraction, "needs_review", False)),
            "is_scanned": bool(getattr(extraction, "is_scanned", False)),
            "columns": columns,
            "rows": rows[:500],
            "row_count": len(rows),
            "csv_text": csv_text,
        }
    )


@router.post("/private-enrichment")
async def ingest_private_enrichment_route(req: PrivateEnrichmentRequest):
    """Store cleaned DataFlow knowledge inside isolated data/private_enrichment/."""
    try:
        res = ingest_dataflow_enrichment(
            title=req.title,
            columns=req.columns,
            sample_rows=req.sample_rows,
            summary_text=req.summary_text,
            dataset_fingerprint=req.dataset_fingerprint,
            row_count=req.row_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=sanitize_error_detail(str(exc))) from exc
    return project_public_response(res)


@router.get("/private-enrichment/stats")
async def private_enrichment_stats_route():
    return project_public_response(get_private_enrichment_stats())
