"""Single-responsibility PDF generator for topic-based exercises with a separate answer key at the end.

Uses PyMuPDF (`fitz.Story` / `insert_htmlbox`) for full Vietnamese UTF-8 rendering:
- Part I (`PHẦN I: ĐỀ BÀI LUYỆN TẬP`): Questions, choices (A/B/C/D) or exercise stems, and source document/page references without inline answers.
- Part II (`PHẦN II: ĐÁP ÁN & GIẢI THÍCH ĐỐI CHIẾU CUỐI TRANG`): Separate answer key table, detailed explanations, and verbatim source quotes placed at the end of the PDF for easy self-checking.
"""

from __future__ import annotations

import datetime as dt
import html
import io
import re
import unicodedata
from typing import Any, Sequence

import pymupdf as fitz  # PyMuPDF

PUA_GLYPH_MAP = {
    "\uf076": "•",  # Wingdings bullet
    "\uf0e8": "→",  # Wingdings right arrow
    "\uf0a7": "▪",  # Wingdings square bullet
    "\uf0b7": "•",  # Symbol bullet
    "\uf0d8": "→",  # Wingdings arrow
    "\uf0de": "←",  # Wingdings left arrow
    "\uf0df": "↑",  # Wingdings up arrow
    "\uf0e1": "↓",  # Wingdings down arrow
    "\uf0fc": "✓",  # Wingdings checkmark
    "\uf0fb": "✗",  # Wingdings cross
    "\uf0e0": "→",  # Wingdings pointer
    "\uf075": "◆",  # Wingdings diamond
    "\uf0a8": "▫",  # Wingdings open box
    "\uf0d0": "→",
    "\uf0d1": "←",
    "\uf0e9": "→",
}


def extract_unresolved_pua_codepoints(text: Any) -> list[str]:
    """Identify any unresolved Unicode Private Use Area codepoints in text."""
    if not text:
        return []
    codes = []
    for ch in str(text):
        cp = ord(ch)
        if (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD) or (0x100000 <= cp <= 0x10FFFD):
            codes.append(f"U+{cp:04X}")
    return codes


def format_unresolved_pua_for_pdf(text: str) -> str:
    """Format unresolved PUA characters into explicit markers for PDF rendering,
    preventing font glyph loss and NUL bytes in the exported PDF."""
    if not text:
        return ""
    chars = []
    for ch in str(text):
        cp = ord(ch)
        if (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD) or (0x100000 <= cp <= 0x10FFFD):
            chars.append(f"[Ký hiệu chưa xác định: U+{cp:04X}]")
        else:
            chars.append(ch)
    return "".join(chars)


def clean_for_pdf_export(value: Any) -> str:
    """Normalize known decorative PUA glyphs to supported readable Unicode,
    remove stray NUL bytes, and omit standalone layout ornaments to guarantee
    clean PDF rendering without NUL bytes or tofu.
    """
    if not value:
        return ""
    text = str(value)
    for glyph, replacement in PUA_GLYPH_MAP.items():
        text = text.replace(glyph, replacement)
    # Strip stray NUL bytes without silently deleting unknown PUA codepoints
    text = text.replace("\x00", "")
    return unicodedata.normalize("NFC", text).strip()


def _esc(value: Any) -> str:
    cleaned = clean_for_pdf_export(value or "")
    formatted = format_unresolved_pua_for_pdf(cleaned)
    return html.escape(formatted)


def _normalize_item(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    """Normalize either a PracticeService question dict or an extracted exercise dict."""
    question_text = clean_for_pdf_export(
        raw.get("question") or raw.get("text") or raw.get("prompt") or ""
    )
    source_context = clean_for_pdf_export(
        raw.get("source_context")
        or (raw.get("source") if isinstance(raw.get("source"), dict) else {}).get("source_context")
        or ""
    )
    choices_raw = raw.get("choices") or []
    choices: list[dict[str, str]] = []
    if isinstance(choices_raw, dict):
        for label in ("A", "B", "C", "D"):
            if label in choices_raw and str(choices_raw[label]).strip():
                choices.append({
                    "label": label,
                    "text": clean_for_pdf_export(choices_raw[label]),
                })
    elif isinstance(choices_raw, list):
        for i, item in enumerate(choices_raw):
            if isinstance(item, dict):
                label = str(item.get("label") or chr(65 + i)).strip()
                text = clean_for_pdf_export(item.get("text") or "")
                if text:
                    choices.append({"label": label, "text": text})
            elif str(item).strip():
                choices.append({"label": chr(65 + i), "text": clean_for_pdf_export(item)})

    raw_answer = raw.get("answer")
    if raw_answer is None:
        raw_answer = raw.get("correct_answer")

    ans_status = str(raw.get("answer_status") or "").strip()
    ans_source = raw.get("answer_source") if isinstance(raw.get("answer_source"), dict) else None

    if raw_answer is not None and str(raw_answer).strip():
        answer = clean_for_pdf_export(raw_answer)
    elif ans_status == "unverified":
        answer = "Chưa có đáp án đã xác minh"
    else:
        answer = "Chưa có đáp án chính thức trong tài liệu nguồn (Unavailable)"
        if not ans_status:
            ans_status = "missing"

    explanation = clean_for_pdf_export(
        raw.get("explanation")
        or raw.get("solution")
        or raw.get("ai_solution")
        or ""
    )

    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    source_title = clean_for_pdf_export(
        source.get("title")
        or raw.get("title")
        or raw.get("book_title")
        or raw.get("filename")
        or "Tài liệu học tập"
    )
    page_num = source.get("page_num") or raw.get("page_num") or 1
    snippet = clean_for_pdf_export(
        source.get("snippet")
        or raw.get("evidence_quote")
        or raw.get("quote")
        or ""
    )

    correct_choice_text = ""
    if choices and answer in {"A", "B", "C", "D"}:
        for ch in choices:
            if ch["label"].upper() == answer.upper():
                correct_choice_text = ch["text"]
                break

    raw_texts = [
        str(raw.get("question") or raw.get("text") or raw.get("prompt") or ""),
        str(source_context),
        str(explanation),
        str(snippet),
    ]
    for ch_item in choices:
        raw_texts.append(ch_item.get("text", ""))
    unresolved_symbols = sorted(set(
        code for t in raw_texts for code in extract_unresolved_pua_codepoints(t)
    ))

    if not explanation:
        if ans_status == "model_verified":
            explanation = "Lời giải AI đã qua kiểm tra tự động."
        elif ans_status == "unverified":
            explanation = "Chưa xác minh được lời giải."
        elif ans_status == "missing":
            explanation = "Tài liệu nguồn chưa cung cấp đáp án chính thức."
        else:
            explanation = "Đối chiếu trực tiếp nội dung trích dẫn từ tài liệu nguồn bên dưới."

    return {
        "index": idx,
        "question": question_text or f"Bài tập {idx}",
        "source_context": source_context,
        "choices": choices,
        "answer": answer,
        "correct_choice_text": correct_choice_text,
        "explanation": explanation,
        "source_title": source_title,
        "page_num": page_num,
        "snippet": snippet,
        "answer_status": ans_status,
        "answer_source": ans_source,
        "unresolved_symbols": unresolved_symbols,
    }


def _build_questions_html(
    *,
    title: str,
    topic: str,
    course: str,
    difficulty: str,
    created_label: str,
    items: list[dict[str, Any]],
) -> str:
    difficulty_map = {"easy": "Dễ", "medium": "Trung bình", "hard": "Khó"}
    diff_label = difficulty_map.get(difficulty.lower(), difficulty or "Trung bình")

    question_blocks: list[str] = []
    for item in items:
        choices_html = ""
        if item["choices"]:
            rows = []
            for ch in item["choices"]:
                rows.append(
                    f'<div class="choice-item"><b>{_esc(ch["label"])}.</b> {_esc(ch["text"])}</div>'
                )
            choices_html = f'<div class="choices-box">{"".join(rows)}</div>'

        context_html = ""
        if item.get("source_context"):
            context_html = (
                f'<div class="q-context" style="font-size: 8.8pt; background-color: #f8fafc; '
                f'border-left: 2.5pt solid #475569; padding: 3pt 6pt; margin-bottom: 5pt; color: #334155;">'
                f'<b>[Ngữ cảnh từ tài liệu nguồn]:</b> {_esc(item["source_context"])}'
                f'</div>'
            )

        unresolved_notice = ""
        if item.get("unresolved_symbols"):
            codes_str = ", ".join(item["unresolved_symbols"])
            unresolved_notice = (
                f'<div class="unresolved-notice" style="font-size: 8.5pt; color: #b91c1c; '
                f'background-color: #fef2f2; border-left: 2.5pt solid #dc2626; padding: 3pt 6pt; '
                f'margin-top: 4pt; margin-bottom: 5pt;">'
                f'<b>[Lưu ý rà soát nguồn]:</b> Đề bài chứa ký hiệu chưa xác định ({codes_str}). '
                f'Vui lòng đối chiếu tài liệu gốc để kiểm tra chính xác công thức / ký hiệu.'
                f'</div>'
            )

        question_blocks.append(
            f"""
            <div class="question-card">
                <div class="q-header">
                    <span class="q-num">Câu {item["index"]}.</span>
                    <span class="q-source">[Nguồn: {_esc(item["source_title"])} · Trang {_esc(item["page_num"])}]</span>
                </div>
                {context_html}
                <div class="q-stem">{_esc(item["question"])}</div>
                {unresolved_notice}
                {choices_html}
            </div>
            """
        )

    course_meta = f"<span><b>Môn học:</b> {_esc(course)}</span> · " if course else ""
    return f"""
    <html>
    <head>
        <style>
            body {{
                font-family: sans-serif;
                font-size: 10.5pt;
                line-height: 1.45;
                color: #111111;
            }}
            .brand-bar {{
                border-bottom: 1.5pt solid #111111;
                padding-bottom: 6pt;
                margin-bottom: 10pt;
            }}
            .brand-title {{
                font-size: 14pt;
                font-weight: bold;
                letter-spacing: 0.5pt;
                color: #000000;
            }}
            .brand-sub {{
                font-size: 8.5pt;
                color: #444444;
            }}
            .doc-title {{
                font-size: 13pt;
                font-weight: bold;
                margin-top: 6pt;
                margin-bottom: 4pt;
                color: #000000;
            }}
            .meta-line {{
                font-size: 9pt;
                color: #333333;
                margin-bottom: 12pt;
            }}
            .section-heading {{
                font-size: 11pt;
                font-weight: bold;
                background-color: #f3f4f6;
                padding: 5pt 8pt;
                margin-bottom: 10pt;
                border-left: 3pt solid #111111;
            }}
            .question-card {{
                margin-bottom: 11pt;
                padding-bottom: 8pt;
                border-bottom: 0.5pt solid #d4d4d8;
                break-inside: avoid;
                page-break-inside: avoid;
            }}
            .q-header {{
                margin-bottom: 3pt;
            }}
            .q-num {{
                font-weight: bold;
                font-size: 10.5pt;
            }}
            .q-source {{
                font-size: 8.5pt;
                color: #52525b;
                margin-left: 6pt;
            }}
            .q-stem {{
                margin-bottom: 5pt;
            }}
            .choices-box {{
                margin-left: 10pt;
            }}
            .choice-item {{
                margin-bottom: 2.5pt;
            }}
            .footer-note {{
                margin-top: 12pt;
                font-size: 8.5pt;
                color: #52525b;
                font-style: italic;
            }}
        </style>
    </head>
    <body>
        <div class="brand-bar">
            <div class="brand-title">ARYM</div>
            <div class="brand-sub">Adaptive Revision Yields Mastery · Phiếu bài tập luyện tập có trích dẫn nguồn</div>
        </div>
        <div class="doc-title">{_esc(title)}</div>
        <div class="meta-line">
            {course_meta}<span><b>Chủ đề:</b> {_esc(topic)}</span> ·
            <span><b>Độ khó:</b> {_esc(diff_label)}</span> ·
            <span><b>Số câu:</b> {len(items)}</span> ·
            <span><b>Ngày tạo:</b> {_esc(created_label)}</span>
        </div>
        <div class="section-heading">PHẦN I — ĐỀ BÀI LUYỆN TẬP (Chưa kèm đáp án để tự làm)</div>
        {"".join(question_blocks)}
        <div class="footer-note">
            * Lưu ý: Bảng đáp án và giải thích chi tiết kèm trích dẫn nguyên văn được đặt riêng ở trang cuối của tài liệu này để thuận tiện đối chiếu sau khi làm bài.
        </div>
    </body>
    </html>
    """


def _is_missing_answer(item: dict[str, Any]) -> bool:
    status = item["answer_status"]
    return status == "missing" or (
        not status and ("unavailable" in item["answer"].lower() or "chưa" in item["answer"].lower())
    )


def _build_answer_key_html(
    *,
    topic: str,
    course: str,
    items: list[dict[str, Any]],
) -> str:
    quick_cells = []
    for it in items:
        ans_st = it.get("answer_status")
        if _is_missing_answer(it):
            quick_cells.append(f"<span><b>Câu {it['index']}:</b> Chưa có đáp án chính thức</span>")
        elif ans_st in ("model_solved", "model_output"):
            quick_cells.append(f"<span><b>Câu {it['index']}:</b> {_esc(it['answer'])} (Đề xuất)</span>")
        elif ans_st == "model_verified":
            quick_cells.append(f"<span><b>Câu {it['index']}:</b> {_esc(it['answer'])} (AI đã kiểm tra tự động)</span>")
        elif ans_st == "unverified":
            quick_cells.append(f"<span><b>Câu {it['index']}:</b> Chưa có đáp án đã xác minh</span>")
        else:
            quick_cells.append(f"<span><b>Câu {it['index']}:</b> {_esc(it['answer'])}</span>")
    quick_summary = " &nbsp;|&nbsp; ".join(quick_cells)

    detail_blocks: list[str] = []
    for item in items:
        ans_display = _esc(item["answer"])
        if item["correct_choice_text"]:
            ans_display = f"{ans_display} — {_esc(item['correct_choice_text'])}"

        status_label = ""
        ans_st = item.get("answer_status")
        if _is_missing_answer(item):
            ans_heading = f"Câu {item['index']} — Trạng thái đáp án: Chưa có đáp án chính thức"
            status_label = ' <span style="font-size: 8pt; color: #b91c1c; font-weight: bold;">[Chưa có đáp án chính thức trong tài liệu nguồn]</span>'
        elif ans_st in ("model_solved", "model_output"):
            ans_heading = f"Câu {item['index']} — Đáp án đề xuất bởi mô hình: {ans_display}"
            status_label = ' <span style="font-size: 8pt; color: #0369a1; font-weight: bold;">[Lời giải đề xuất bởi mô hình]</span>'
        elif ans_st == "model_verified":
            ans_heading = f"Câu {item['index']} — Lời giải AI đã qua kiểm tra tự động: {ans_display}"
        elif ans_st == "unverified":
            ans_heading = f"Câu {item['index']} — Chưa xác minh được đáp án: {ans_display}"
        elif ans_st == "source_document":
            ans_heading = f"Câu {item['index']} — Đáp án từ tài liệu gốc: {ans_display}"
            status_label = ' <span style="font-size: 8pt; color: #15803d; font-weight: bold;">[Đáp án từ tài liệu gốc]</span>'
        else:
            ans_heading = f"Câu {item['index']} — Đáp án: {ans_display}"

        quote_html = ""
        if item["snippet"]:
            quote_html = (
                f'<div class="ans-quote"><b>Trích đoạn nguồn ({_esc(item["source_title"])}, '
                f'trang {_esc(item["page_num"])}):</b> “{_esc(item["snippet"])}”</div>'
            )

        ans_src_html = ""
        if item.get("answer_source"):
            ans_src = item["answer_source"]
            ans_src_title = ans_src.get("title") or item["source_title"]
            ans_src_page = ans_src.get("page_num") or item["page_num"]
            ans_src_html = f'<div style="font-size: 8.5pt; color: #374151; margin-bottom: 2pt;"><b>Nguồn đối chiếu đáp án:</b> {_esc(ans_src_title)} · Trang {_esc(ans_src_page)}</div>'

        context_note = ""
        if item.get("source_context"):
            context_note = (
                f'<div style="font-size: 8.5pt; color: #475569; margin-bottom: 2pt;">'
                f'<b>Ngữ cảnh tài liệu nguồn:</b> {_esc(item["source_context"])}</div>'
            )

        ans_unresolved_html = ""
        if item.get("unresolved_symbols"):
            codes_str = ", ".join(item["unresolved_symbols"])
            ans_unresolved_html = (
                f'<div style="font-size: 8.5pt; color: #b91c1c; margin-top: 2pt; margin-bottom: 3pt;">'
                f'<b>[Lưu ý rà soát nguồn]:</b> Đề bài chứa ký hiệu chưa xác định ({codes_str}).'
                f'</div>'
            )

        detail_blocks.append(
            f"""
            <div class="ans-card">
                <div class="ans-line">
                    <b>{ans_heading}</b>{status_label}
                    <span class="ans-src">[{_esc(item["source_title"])} · Trang {_esc(item["page_num"])}]</span>
                </div>
                {ans_src_html}
                {context_note}
                {ans_unresolved_html}
                <div class="ans-expl"><b>Giải thích / Ghi chú:</b> {_esc(item["explanation"])}</div>
                {quote_html}
            </div>
            """
        )

    course_str = f" ({_esc(course)})" if course else ""
    return f"""
    <html>
    <head>
        <style>
            body {{
                font-family: sans-serif;
                font-size: 10pt;
                line-height: 1.45;
                color: #111111;
            }}
            .answer-banner {{
                border-top: 2pt solid #000000;
                border-bottom: 1pt solid #000000;
                padding: 6pt 0;
                margin-bottom: 10pt;
            }}
            .answer-title {{
                font-size: 12.5pt;
                font-weight: bold;
                color: #000000;
            }}
            .answer-sub {{
                font-size: 8.5pt;
                color: #444444;
            }}
            .quick-grid {{
                background-color: #f4f4f5;
                border: 0.8pt solid #a1a1aa;
                padding: 7pt 10pt;
                margin-bottom: 12pt;
                font-size: 9.5pt;
            }}
            .ans-card {{
                margin-bottom: 10pt;
                padding-bottom: 7pt;
                border-bottom: 0.5pt solid #d4d4d8;
                break-inside: avoid;
                page-break-inside: avoid;
            }}
            .ans-line {{
                margin-bottom: 3pt;
            }}
            .ans-src {{
                font-size: 8.5pt;
                color: #52525b;
                margin-left: 6pt;
            }}
            .ans-expl {{
                margin-bottom: 3pt;
            }}
            .ans-quote {{
                font-size: 8.8pt;
                color: #3f3f46;
                font-style: italic;
                margin-left: 8pt;
            }}
        </style>
    </head>
    <body>
        <div class="answer-banner">
            <div class="answer-title">PHẦN II — BẢNG ĐÁP ÁN &amp; GIẢI THÍCH ĐỐI CHIẾU CUỐI TRANG</div>
            <div class="answer-sub">ARYM · Adaptive Revision Yields Mastery — Chủ đề: {_esc(topic)}{course_str}</div>
        </div>
        <div class="quick-grid">
            <b>Bảng tra nhanh đáp án:</b><br/>
            {quick_summary}
        </div>
        {"".join(detail_blocks)}
    </body>
    </html>
    """


def _render_html_story_to_doc(doc: fitz.Document, html_content: str) -> int:
    """Paginate an HTML story across one or more A4 pages using PyMuPDF Story."""
    mediabox = fitz.paper_rect("a4")
    margin = 36  # 0.5 inch margin
    where = fitz.Rect(margin, margin, mediabox.width - margin, mediabox.height - margin - 24)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    story = fitz.Story(html=html_content)
    pages_added = 0
    while True:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages_added += 1
        if not more:
            break
    writer.close()

    section_doc = fitz.open("pdf", buf.getvalue())
    try:
        doc.insert_pdf(section_doc)
    finally:
        section_doc.close()
    return pages_added


def generate_exercise_worksheet_pdf(
    *,
    topic: str,
    questions: Sequence[dict[str, Any]],
    course: str = "",
    difficulty: str = "medium",
    title: str = "",
) -> bytes:
    """Generate a PDF binary containing topic exercises and a separate answer key on the final page(s)."""
    normalized = [
        _normalize_item(dict(item), idx)
        for idx, item in enumerate(questions, start=1)
        if isinstance(item, dict)
    ]
    if not normalized:
        raise ValueError("Không có câu hỏi hoặc bài tập nào để xuất PDF.")

    clean_topic = (topic or "Chủ đề ôn tập").strip()
    clean_course = (course or "").strip()
    doc_title = (title or f"Bài tập theo chủ đề: {clean_topic}").strip()
    now_label = dt.datetime.now().strftime("%d/%m/%Y %H:%M")

    questions_html = _build_questions_html(
        title=doc_title,
        topic=clean_topic,
        course=clean_course,
        difficulty=difficulty,
        created_label=now_label,
        items=normalized,
    )
    answer_key_html = _build_answer_key_html(
        topic=clean_topic,
        course=clean_course,
        items=normalized,
    )

    doc = fitz.open()
    try:
        # Part I: Questions pages
        question_page_count = _render_html_story_to_doc(doc, questions_html)
        # Part II: Separate Answer Key & Explanations page(s) at the end of the PDF
        _render_html_story_to_doc(doc, answer_key_html)

        # Stamp page numbers in footer
        total_pages = len(doc)
        for page_index, page in enumerate(doc, start=1):
            footer_rect = fitz.Rect(36, page.rect.height - 26, page.rect.width - 36, page.rect.height - 10)
            section_tag = "Đáp án đối chiếu cuối trang" if page_index > question_page_count else "Đề bài luyện tập"
            page.insert_htmlbox(
                footer_rect,
                f'<div style="font-family: sans-serif; font-size: 8pt; color: #52525b;">'
                f'ARYM · Adaptive Revision Yields Mastery — {_esc(section_tag)} · Trang {page_index}/{total_pages}'
                f'</div>',
            )

        buf = io.BytesIO()
        doc.save(buf, garbage=4, deflate=True)
        return buf.getvalue()
    finally:
        doc.close()
