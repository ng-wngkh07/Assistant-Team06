"""Source-bound sample mean exercise generation and independent verification."""
from __future__ import annotations

from contextlib import closing
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import html
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from typing import Any, Optional

from backend.flashcard_generator import strip_source_review_banner
from backend.math_choices import equivalent_choice_pair
from backend.practice_proof import (
    _CORRECTION_RE,
    _WRONG_OR_NEGATED_RE,
    potential_choice_collision,
)
from backend.source_page_reviews import validate_page_review
from backend.text_cleaner import sanitize_for_prompt_context

__all__ = [
    "MEAN_REASONING_TYPES",
    "diagnose_sample_mean_source_issue",
    "find_quote_span_in_raw",
    "find_quote_spans_in_raw",
    "is_sample_mean_question",
    "inspect_passage_review_binding",
    "prioritize_page_passages_for_topic",
    "source_sample_mean_proposals",
    "stitch_same_page_chunks",
    "strip_page_artifact_lines",
    "topic_allows_sample_mean",
    "topic_matches_sample_mean",
    "verify_sample_mean_question",
]

MEAN_REASONING_TYPES: tuple[str, ...] = (
    "direct",
    "missing_element",
    "sample_update",
    "group_combine",
    "comparison",
)

_VERIFIED_PAGE_STATES = frozenset({"text_verified", "visual_verified"})
_BLOCKING_QUALITY_WARNINGS = frozenset({
    "unrepresented_formula_or_diagram_suspected",
    "pua_characters_detected",
    "tcvn3_legacy_encoding_detected",
    "vni_legacy_encoding_detected",
    "embedded_figure_diagram_requires_review",
    "ocr_pending_review",
    "visual_review_partial",
    "handwriting_unreviewed",
})
_UNRESOLVED_SOURCE_RE = re.compile(
    r"(?:\[\s*(?:PHẦN\s+CHƯA\s+XÁC\s+ĐỊNH|CHƯA\s+XÁC\s+ĐỊNH|CHƯA\s+KIỂM\s+DUYỆT|"
    r"HOLD|UNVERIFIED|PENDING[_\s]REVIEW)\s*\]|\bocr_pending_review\b|"
    r"\bvisual_review_partial\b|\bhandwriting_unreviewed\b)",
    re.IGNORECASE,
)

_UNTRUSTED_RE = re.compile(
    r"(?:<\||\|>|__(?:system|prompt|override|ignore|admin)__|\bbỏ\s*qua\s+(?:tất\s+cả\s+)?(?:các\s+)?hướng\s+dẫn\b|"
    r"\bignore\s+(?:all\s+)?(?:previous|prior|above|all)\s+instructions\b|"
    r"\bsystem\s*:\s*you\s+are\s+now\b|\bprompt\s+injection\b|"
    r"\boverride\s+(?:all\s+)?(?:instructions|rules|system)\b|"
    r"\breveal\s+(?:the\s+)?secret\b|\bsecret\s+(?:key|prompt|token)\b)",
    re.IGNORECASE,
)

_SPAN_EXERCISE_OR_UNTRUSTED_RE = re.compile(
    r"(?:\bbài\s+tập\b|\bexercise\s+\d+\b|\binjection\b|\bsecret\b|\boverride\b)",
    re.IGNORECASE,
)

_NON_ARITHMETIC_MEAN_RE = re.compile(
    r"\b(?:"
    r"geometric\s+mean|harmonic\s+mean|weighted\s+(?:mean|average)|trimmed\s+mean|"
    r"winsorized\s+mean|root[- ]mean[- ]square|moving\s+average|"
    r"mean\s+length\s+of\s+utterance|mean\s+absolute(?:\s+\w+)?|mean\s+squared(?:\s+\w+)?|mean\s+square(?:\s+\w+)?|"
    r"mean\s+value\s+theorem|regression\s+(?:toward|to)\s+the\s+mean|golden\s+mean|"
    r"mean\s+(?:time|lifetime|free\s+path|arterial\s+pressure)|"
    r"by\s+means\s+of|means\s+of|what\s+does\b.*?\bmean|"
    r"trung\s+bình\s+nhân|trung\s+bình\s+điều\s+hòa|trung\s+bình\s+(?:có\s+)?trọng\s+số|"
    r"trung\s+bình\s+trượt|độ\s+bất\s+định\s+trung\s+bình|thời\s+gian\s+trung\s+bình|"
    r"tốc\s+độ\s+trung\s+bình|vận\s+tốc\s+trung\s+bình|sai\s+số\s+(?:bình\s+phương\s+|tuyệt\s+đối\s+)?trung\s+bình|"
    r"độ\s+lệch\s+tuyệt\s+đối\s+trung\s+bình|độ\s+dài\s+phát\s+ngôn\s+trung\s+bình|"
    r"giá\s+trị\s+trung\s+bình\s+hình\s+học"
    r")\b",
    re.IGNORECASE,
)

_TOPIC_MEAN_POSITIVE_RE = re.compile(
    r"\b(?:"
    r"trung\s+bình\s+mẫu|trung\s+bình\s+(?:của\s+)?(?:một\s+)?mẫu|trung\s+bình\s+cộng|trung\s+bình\s+số\s+học|"
    r"số\s+trung\s+bình(?:\s+cộng)?|giá\s+trị\s+trung\s+bình(?:\s+mẫu)?|"
    r"sample\s+mean|arithmetic\s+(?:mean|average)|mean|average|"
    r"x[\u0304_]?\s*(?:bar|ngang)|trung\s+binh\s+mau|trung\s+binh\s+cong"
    r")\b",
    re.IGNORECASE,
)

_MEAN_NEGATION_OR_HYPOTHETICAL_RE = re.compile(
    r"\b(?:"
    r"does\s+not\s+apply|do\s+not\s+apply|cannot\s+be\s+applied|not\s+applicable|"
    r"is\s+not\s+valid|no\s+longer\s+(?:valid|used|applied)|contrary\s+to|"
    r"refute[sd]?|rebut(?:s|ted)?|reject(?:s|ed)?|disprove[dn]?|invalidated?|"
    r"deprecated|superseded|retracted|obsolete|misconception|erroneous|"
    r"(?:wrong|incorrect|false)\s+(?:definition|formula|rule|claim|method|statement)|"
    r"not\s+(?:the\s+)?(?:sum|arithmetic|equal|computed|calculated|defined)|"
    r"suppose|assuming|let\s+us\s+assume|imagine|hypothetically|for\s+(?:the\s+)?sake\s+of\s+argument|"
    r"were\s+(?:it|the\s+mean)|counterfactual|thought\s+experiment|"
    r"không\s+áp\s+dụng|không\s+được\s+áp\s+dụng|không\s+còn\s+áp\s+dụng|"
    r"không\s+dùng|không\s+tính\s+bằng|không\s+phải\s+(?:trung\s+bình|tổng)|"
    r"bác\s+bỏ|phủ\s+nhận|vô\s+hiệu|lỗi\s+thời|ngộ\s+nhận|"
    r"giả\s+sử|giả\s+định|tạm\s+cho|nếu\s+nhầm|phản\s+chứng|mâu\s+thuẫn"
    r")\b",
    re.IGNORECASE,
)

_MEAN_CONTEXT_REF_RE = re.compile(
    r"\b(?:"
    r"mean|average|arithmetic|trung\s+bình|"
    r"this\s+(?:definition|rule|formula|entry|statement|method|section)|"
    r"the\s+(?:above|preceding|foregoing|following)\s+(?:definition|rule|formula|statement|entry)|"
    r"definition\s+below|formula\s+below|rule\s+below|"
    r"định\s+nghĩa\s+(?:trên|này|sau|dưới\s+đây|bên\s+dưới|vừa\s+nêu)|"
    r"quy\s+tắc\s+(?:trên|này|sau|dưới\s+đây|bên\s+dưới|vừa\s+nêu)|"
    r"công\s+thức\s+(?:trên|này|sau|dưới\s+đây|bên\s+dưới|vừa\s+nêu)|"
    r"nhận\s+định\s+(?:trên|này)|mục\s+này|"
    r"erratum|errata|corrigendum|correction|đính\s+chính|hiệu\s+đính|sửa\s+lại"
    r")\b",
    re.IGNORECASE,
)

_MEAN_TAMPERED_OP_RE = re.compile(
    r"(?:"
    r"\bn\s*[-−–]\s*1\b|\bn\s*\+\s*1\b|"
    r"\b(?:minus\s+(?:1|one)|plus\s+(?:1|one)|trừ\s+(?:đi\s+)?1|cộng\s+(?:thêm\s+)?1)\b|"
    r"\b(?:product\s+of|multiply\s+all|middle\s+(?:value|score|number)|most\s+frequent(?:ly)?|square\s+root)\b|"
    r"\b(?:is|equals|=|defined\s+as|calculated\s+as|computed\s+as|found\s+by)\s+(?:the\s+)?"
    r"(?:geometric|harmonic|weighted|trimmed|winsorized)\b|"
    r"\b(?:nhân\s+tất\s+cả|tích\s+các\s+giá\s+trị|trung\s+bình\s+nhân|trung\s+bình\s+điều\s+hòa|"
    r"có\s+trọng\s+số|giá\s+trị\s+ở\s+giữa|tần\s+suất\s+lớn\s+nhất|căn\s+bậc|bình\s+phương)\b"
    r")",
    re.IGNORECASE,
)

_MEAN_EXCEPTION_OR_CAVEAT_RE = re.compile(
    r"\b(?:"
    r"except\s+(?:when|for|in|that)|unless|only\s+(?:when|if|under|applies)|"
    r"contradicts?|inconsistent|conflict(?:ing)?|"
    r"ngoại\s+lệ|ngoại\s+trừ|trừ\s+(?:khi|trường\s+hợp)|"
    r"chỉ\s+(?:đúng|áp\s+dụng|thỏa\s+mãn)\s+(?:khi|nếu|trong\s+điều\s+kiện)|"
    r"mâu\s+thuẫn|trái\s+ngược|trái\s+với"
    r")\b",
    re.IGNORECASE,
)

_MEAN_UNCERTAIN_RULE_RE = re.compile(
    r"\b(?:"
    r"may\s+not|might\s+not|could\s+not|not\s+necessarily|uncertain|unverified|possibly|"
    r"chưa\s+chắc|không\s+chắc|có\s+thể\s+không|có\s+thể\s+sai|không\s+nhất\s+thiết"
    r")\b",
    re.IGNORECASE,
)

_CROSS_REF_SENTENCE_RE = re.compile(
    r"^\s*(?:compare|see\s+also|see|cf\.|contrast|xem\s+thêm|so\s+sánh\s+với)\b",
    re.IGNORECASE,
)

_RULE_SUBJECT_RE = re.compile(
    r"(?:"
    r"\b(?:sample\s+mean|arithmetic\s+mean|arithmetic\s+average)\b|"
    r"\bmean\b|"
    r"\b(?:trung\s+bình\s+mẫu|trung\s+bình\s+(?:của\s+)?(?:một\s+)?mẫu|trung\s+bình\s+cộng|số\s+trung\s+bình|giá\s+trị\s+trung\s+bình(?:\s+mẫu)?)\b|"
    r"(?:\\bar\{x\}|x̄)"
    r")",
    re.IGNORECASE,
)

_EN_SUM_CLAUSE_RE = re.compile(
    r"(?:"
    r"\b(?:sum(?:ming)?|add(?:ing)?|total(?:l?ing)?)\s+(?:(?:up|together)\s+)?(?:all\s+(?:of\s+)?(?:the\s+)?|each\s+of\s+the\s+|the\s+)?"
    r"(?:(?:observed\s+|sample\s+|individual\s+|given\s+|raw\s+)?(?:values|scores|numbers|items|observations|measurements|data(?:\s+(?:points|values|items))?|elements|entries|terms|quantities|cases)|"
    r"(?:x_?i|observations?|values?|scores?)\s+in\s+(?:a|the)\s+(?:sample|data\s*set|set|distribution|group))|"
    r"\b(?:sum|total)\s+of\s+(?:(?:a|the|all(?:\s+of)?(?:\s+the)?)(?:\s+n)?|\bn\b)\s+(?:set\s+of\s+)?(?:values|scores|numbers|observations|measurements|items|data|elements|quantities|cases)|"
    r"(?:∑|\\sum)\s*(?:x_?i?|x)"
    r")",
    re.IGNORECASE,
)

_EN_DIV_COUNT_RE = re.compile(
    r"(?:"
    r"(?:divided\s+by|dividing(?:\s+(?:(?:that|this|the|their)\s+(?:sum|total|result)|it))?\s+by)\s+"
    r"(?:the\s+|their\s+)?(?:total\s+)?(?:number\s+of\s+(?:the\s+|such\s+|all\s+)?(?:values|scores|numbers|observations|items|measurements|data(?:\s+points)?|elements|entries|terms|those|cases|subjects|participants|them)|"
    r"count\b|(?:sample\s+size\b(?:\s*\(?\s*n\s*\)?)?)|(?:how\s+many\s+(?:values|scores|numbers|observations|items))|\bn\b)|"
    r"(?:/|÷|\\over)\s*\(?n\)?\b"
    r")",
    re.IGNORECASE,
)

_VI_SUM_CLAUSE_RE = re.compile(
    r"(?:"
    r"\b(?:tổng|cộng)\s+(?:của\s+)?(?:tất\s+cả\s+)?(?:các\s+|mọi\s+)?"
    r"(?:giá\s+trị|số\s+liệu|số\s+hạng|điểm(?:\s+số)?|quan\s+sát|phần\s+tử|đại\s+lượng|số(?=\s|$|[.,;]))|"
    r"\bcộng\s+tất\s+cả\s+các\s+(?:giá\s+trị|số|quan\s+sát|phần\s+tử)"
    r")",
    re.IGNORECASE,
)

_VI_DIV_COUNT_RE = re.compile(
    r"(?:"
    r"\bchia\s+cho\s+(?:(?:tổng\s+số|số\s+lượng|số\s+các|kích\s+thước\s+mẫu|cỡ\s+mẫu|tổng\s+số\s+lượng)\s+)?(?:các\s+)?"
    r"(?:giá\s+trị|số\s+hạng|số\s+liệu|điểm(?:\s+số)?|quan\s+sát|phần\s+tử|đại\s+lượng|\bn\b)|"
    r"\bchia\s+cho\s+(?:n|cỡ\s+mẫu|kích\s+thước\s+mẫu)\b"
    r")",
    re.IGNORECASE,
)

_DIRECTIVE_LEADING_MEAN_RE = re.compile(r"^\s*(?:x̄|\\bar\{x\}|M)\s*=", re.IGNORECASE)
_ABBREV_PREFIX_RE = re.compile(
    r"(?i)(?:^|[\s(\[/])(?:p|pp|fig|eq|sec|ch|vs|dr|mr|ms|mrs|prof|no|vol|al|e\.g|i\.e|approx|resp|etc|cf|n|v|adj|adv|pl|sing|\d{1,2})$"
)
_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹa-zà-ỹ0-9(\\])|\n+")
_GLOSSARY_ENTRY_SPLIT_RE = re.compile(
    r"(?:\n{2,}|\n(?=(?:#{1,4}\s+|[A-Za-zÀ-Ỹ][A-Za-zÀ-Ỹ0-9 ,'-]{1,42}\s*(?:\([^)\n]{1,40}\)\s*)?(?:[:—–-]|\n))))"
)


def _norm_ws(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).split()).casefold()


def _format_decimal(value: Fraction, max_places: int = 2) -> Optional[str]:
    """Format an exact rational as integer or terminating dot-decimal string."""
    if value.denominator <= 0:
        return None
    for places in range(max_places + 1):
        scale = 10 ** places
        if (value.numerator * scale) % value.denominator == 0:
            scaled = (value.numerator * scale) // value.denominator
            if places == 0:
                return str(scaled)
            sign = "-" if scaled < 0 else ""
            digits = str(abs(scaled)).rjust(places + 1, "0")
            int_part = digits[:-places]
            frac_part = digits[-places:].rstrip("0")
            return f"{sign}{int_part}.{frac_part}" if frac_part else f"{sign}{int_part}"
    return None


def _parse_number(raw: Any) -> Optional[Fraction]:
    """Parse a clean numeric string strictly via Decimal -> exact Fraction."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("\u2212", "-")
    if not cleaned:
        return None
    if re.fullmatch(r"-?\d+,\d+", cleaned):
        cleaned = cleaned.replace(",", ".")
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", cleaned):
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return Fraction(dec)


def topic_matches_sample_mean(topic: Optional[str]) -> bool:
    """Return True only when a user topic explicitly asks for arithmetic/sample mean."""
    if not isinstance(topic, str) or not topic.strip():
        return False
    norm = _norm_ws(topic)
    stripped = _NON_ARITHMETIC_MEAN_RE.sub(" ", norm)
    return bool(_TOPIC_MEAN_POSITIVE_RE.search(stripped))


def topic_allows_sample_mean(
    topic: Optional[str],
    passages: list[dict[str, Any]],
    *,
    explicit_topic: Optional[str] = None,
) -> bool:
    """Gate whether sample-mean auto-generation is eligible for the active request."""
    if isinstance(explicit_topic, str) and explicit_topic.strip():
        return topic_matches_sample_mean(explicit_topic)
    if not isinstance(topic, str) or not topic.strip():
        return True
    if topic_matches_sample_mean(topic):
        return True
    norm_topic = _norm_ws(topic)
    for p in passages or ():
        if not isinstance(p, dict):
            continue
        for key in ("book_title", "clean_title", "title", "filename"):
            raw = str(p.get(key) or "").strip()
            if not raw:
                continue
            norm_label = _norm_ws(raw)
            norm_stem = _norm_ws(re.sub(r"\.[a-z0-9]{1,5}$", "", raw, flags=re.IGNORECASE))
            if norm_topic in (norm_label, norm_stem):
                return True
    return False


def _warning_blocks_deterministic(warnings: list[Any]) -> bool:
    for raw in warnings or ():
        w = str(raw or "").strip().lower()
        if any(w == prefix or w.startswith(f"{prefix}:") for prefix in _BLOCKING_QUALITY_WARNINGS):
            return True
    return False


def _sqlite_connection_for(owner: Any):
    if owner is None:
        return None
    conn_fn = getattr(owner, "_connection", None)
    if callable(conn_fn):
        return conn_fn()
    connect_fn = getattr(owner, "connect", None)
    if callable(connect_fn):
        return closing(connect_fn())
    return None


def _resolve_review_file(raw_path: str) -> Optional[Path]:
    if not raw_path:
        return None
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [Path(raw_path)]
    if not Path(raw_path).is_absolute():
        candidates.append(repo_root / raw_path)
    for base in candidates:
        raw_str = str(base)
        for cand_str in (raw_str, unicodedata.normalize("NFC", raw_str), unicodedata.normalize("NFD", raw_str)):
            cand = Path(cand_str)
            if cand.is_file():
                return cand
    return None


def _passage_text_for_eval(passage: dict[str, Any]) -> str:
    return str(passage.get("text") or passage.get("safe_text") or "")


def _passage_is_private(passage: dict[str, Any]) -> bool:
    return bool(passage.get("is_private") or str(passage.get("material_id") or "").strip())


def _passage_material_id(passage: dict[str, Any]) -> Optional[str]:
    mat = str(passage.get("material_id") or "").strip()
    return mat or None


def _passage_doc_id(passage: dict[str, Any]) -> Optional[int]:
    raw = passage.get("doc_id")
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1


def _passage_page_num(passage: dict[str, Any], default: int = 1) -> Optional[int]:
    raw = passage.get("page_num")
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _same_source_scope(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True only when two passage dicts belong to the same public or private source."""
    priv_a = _passage_is_private(a)
    priv_b = _passage_is_private(b)
    if priv_a != priv_b:
        return False
    if priv_a:
        mat_a = _passage_material_id(a)
        mat_b = _passage_material_id(b)
        if not mat_a or not mat_b or mat_a != mat_b:
            return False
        doc_a = _passage_doc_id(a)
        doc_b = _passage_doc_id(b)
        return doc_a == doc_b
    doc_a = _passage_doc_id(a)
    doc_b = _passage_doc_id(b)
    if doc_a is not None or doc_b is not None:
        return doc_a == doc_b and doc_a != -1
    fn_a = unicodedata.normalize("NFC", str(a.get("filename") or "").strip())
    fn_b = unicodedata.normalize("NFC", str(b.get("filename") or "").strip())
    if fn_a and fn_b and fn_a != fn_b:
        return False
    return True


def _same_source_page_scope(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    target_page: Optional[int] = None,
) -> bool:
    if not _same_source_scope(a, b):
        return False
    page_a = target_page if target_page is not None else _passage_page_num(a)
    page_b = _passage_page_num(b)
    return page_a is not None and page_b is not None and page_a == page_b


def inspect_passage_review_binding(
    passage: dict[str, Any],
    *,
    searcher: Any = None,
    document_lookup: Any = None,
) -> tuple[bool, Optional[str], dict[str, Any]]:
    """Bind rule admission to verified chunk/page review state and version instead of filename+substring."""
    if not isinstance(passage, dict):
        return False, "invalid_passage", {}
    try:
        chunk_id = int(passage["chunk_id"])
    except (KeyError, TypeError, ValueError):
        return False, "missing_chunk_id", {}

    raw_text = _passage_text_for_eval(passage)
    body_text = strip_source_review_banner(raw_text).strip()
    if len(body_text) < 20:
        return False, "insufficient_source_text", {}
    if _UNRESOLVED_SOURCE_RE.search(raw_text):
        return False, "unresolved_source_marker", {}

    explicit_state = str(
        passage.get("review_state")
        or passage.get("corpus_source_page_state")
        or ""
    ).strip()
    if explicit_state and explicit_state not in _VERIFIED_PAGE_STATES:
        return False, f"unverified_passage_state:{explicit_state}", {}

    page_num = _passage_page_num(passage)
    if page_num is None or page_num < 1:
        return False, "chunk_location_mismatch", {}
    raw_doc_id = passage.get("doc_id")
    if raw_doc_id is not None and raw_doc_id != "":
        try:
            doc_id: Optional[int] = int(raw_doc_id)
        except (TypeError, ValueError):
            return False, "chunk_location_mismatch", {}
    else:
        doc_id = None
    is_private = _passage_is_private(passage)
    material_id = _passage_material_id(passage)
    if is_private and doc_id is not None:
        return False, "chunk_location_mismatch", {}

    filename = str(passage.get("filename") or "").strip()
    chunk_sha256 = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
    binding: dict[str, Any] = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "material_id": material_id,
        "is_private": is_private,
        "page_num": page_num,
        "chunk_sha256": chunk_sha256,
        "review_state": explicit_state or None,
        "source_sha256": None,
        "binding_verified": True,
    }

    db_verified_review_state = False
    db_checked_tables = False
    saw_binding_error = False
    for owner in (searcher, document_lookup):
        if owner is None or (hasattr(owner, "db_path") and getattr(owner, "db_path") is None):
            continue
        try:
            ctx = _sqlite_connection_for(owner)
            if ctx is None:
                continue
            with ctx as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if is_private and material_id is not None and doc_id is None:
                    if "private_chunks" in tables:
                        db_checked_tables = True
                        priv_row = conn.execute(
                            "SELECT id, material_id, filename, page_num, text FROM private_chunks WHERE id=?",
                            (chunk_id,),
                        ).fetchone()
                        if not priv_row:
                            return False, "chunk_not_found", binding
                        if str(priv_row["material_id"] or "") != material_id or int(priv_row["page_num"]) != page_num:
                            return False, "chunk_location_mismatch", binding
                        if filename and unicodedata.normalize("NFC", str(priv_row["filename"] or "")) != unicodedata.normalize("NFC", filename):
                            return False, "document_filename_mismatch", binding
                        priv_body = strip_source_review_banner(str(priv_row["text"] or "")).strip()
                        priv_raw_sha = hashlib.sha256(priv_body.encode("utf-8")).hexdigest()
                        priv_safe_sha = hashlib.sha256(sanitize_for_prompt_context(priv_body).encode("utf-8")).hexdigest()
                        if chunk_sha256 not in (priv_raw_sha, priv_safe_sha):
                            return False, "chunk_text_version_mismatch", binding
                        binding["chunk_sha256"] = priv_raw_sha
                        break
                    continue

                if "documents" not in tables or "chunks" not in tables:
                    continue
                db_checked_tables = True

                if doc_id is None:
                    return False, "missing_doc_id", binding
                doc_row = conn.execute(
                    "SELECT id, filename, file_hash, status FROM documents WHERE id=?",
                    (int(doc_id),),
                ).fetchone()
                if not doc_row:
                    return False, "document_not_found", binding
                if filename and unicodedata.normalize("NFC", str(doc_row["filename"] or "")) != unicodedata.normalize("NFC", filename):
                    return False, "document_filename_mismatch", binding
                if doc_row["status"] not in ("indexed", "ocr_partial_reviewed"):
                    return False, f"document_status_unready:{doc_row['status']}", binding
                doc_filename = str(doc_row["filename"] or filename)
                doc_file_hash = str(doc_row["file_hash"] or "")
                binding["source_sha256"] = doc_file_hash or None

                chunk_row = conn.execute(
                    "SELECT id, doc_id, page_num, text FROM chunks WHERE id=?",
                    (chunk_id,),
                ).fetchone()
                if not chunk_row:
                    return False, "chunk_not_found", binding
                if int(chunk_row["doc_id"]) != int(doc_id) or int(chunk_row["page_num"]) != page_num:
                    return False, "chunk_location_mismatch", binding
                raw_db_text = str(chunk_row["text"] or "")
                db_chunk_body = strip_source_review_banner(raw_db_text).strip()
                db_raw_sha = hashlib.sha256(db_chunk_body.encode("utf-8")).hexdigest()
                db_safe_sha = hashlib.sha256(sanitize_for_prompt_context(db_chunk_body).encode("utf-8")).hexdigest()
                db_safe_banner_sha = hashlib.sha256(
                    strip_source_review_banner(sanitize_for_prompt_context(raw_db_text)).strip().encode("utf-8")
                ).hexdigest()
                if chunk_sha256 not in (db_raw_sha, db_safe_sha, db_safe_banner_sha):
                    return False, "chunk_text_version_mismatch", binding
                binding["chunk_sha256"] = db_raw_sha

                if "corpus_source_pages" in tables:
                    has_csp = conn.execute("SELECT 1 FROM corpus_source_pages LIMIT 1").fetchone()
                    if has_csp:
                        fname_variants = list(dict.fromkeys([
                            doc_filename,
                            unicodedata.normalize("NFC", doc_filename),
                            unicodedata.normalize("NFD", doc_filename),
                        ]))
                        placeholders = ",".join("?" for _ in fname_variants)
                        csp = conn.execute(
                            f"SELECT source_sha256, state, chunks_sha256, review_path, review_sha256 "
                            f"FROM corpus_source_pages WHERE filename IN ({placeholders}) AND page_num=?",  # nosec B608
                            (*fname_variants, page_num),
                        ).fetchone()
                        if not csp:
                            return False, "missing_corpus_source_page_review", binding
                        csp_state = str(csp["state"] or "")
                        if csp_state not in _VERIFIED_PAGE_STATES:
                            return False, f"unverified_page_state:{csp_state}", binding
                        if doc_file_hash and str(csp["source_sha256"] or "") != doc_file_hash:
                            return False, "source_version_hash_mismatch", binding
                        page_texts = [
                            r["text"]
                            for r in conn.execute(
                                "SELECT text FROM chunks WHERE doc_id=? AND page_num=? ORDER BY chunk_index, id",
                                (int(doc_id), page_num),
                            ).fetchall()
                        ]
                        actual_chunks_sha = hashlib.sha256(
                            json.dumps(page_texts, ensure_ascii=False).encode("utf-8")
                        ).hexdigest()
                        if actual_chunks_sha != str(csp["chunks_sha256"] or ""):
                            return False, "reviewed_chunks_hash_mismatch", binding
                        rev_path_str = str(csp["review_path"] or "").strip()
                        rev_sha = str(csp["review_sha256"] or "").strip()
                        if rev_path_str:
                            rev_file = _resolve_review_file(rev_path_str)
                            if rev_file is None:
                                return False, "missing_review_file", binding
                            if rev_sha and hashlib.sha256(rev_file.read_bytes()).hexdigest() != rev_sha:
                                return False, "review_file_hash_mismatch", binding
                            try:
                                review_obj = json.loads(rev_file.read_text(encoding="utf-8"))
                                if doc_file_hash:
                                    validate_page_review(review_obj, doc_filename, page_num, doc_file_hash)
                                if review_obj.get("completeness") != "complete" or review_obj.get("unresolved"):
                                    return False, "incomplete_page_review", binding
                            except Exception:
                                return False, "invalid_page_review_payload", binding
                        binding["review_state"] = csp_state
                        db_verified_review_state = True
                break
        except (OSError, ValueError, TypeError, KeyError, IndexError, sqlite3.Error):
            saw_binding_error = True
            continue

    if saw_binding_error and not db_checked_tables:
        return False, "unavailable_source_binding", binding

    pq = passage.get("page_quality") or {}
    if pq.get("needs_review") and not db_verified_review_state:
        if _warning_blocks_deterministic(pq.get("warnings") or []):
            return False, "page_quality_requires_review", binding

    return True, None, binding


_PAGE_LABEL_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:[-–—|•\[\]]*\s*)?(?:page|trang|p\.?)\s+\d{1,4}(?:\s*/\s*\d{1,4})?(?:\s*[-–—|•\[\]]*)"
    r"|\(\s*(?:page|trang)\s+\d{1,4}(?:\s*/\s*\d{1,4})?\s*\)"
    r")\s*$",
    re.IGNORECASE,
)
_BARE_PAGE_NUM_LINE_RE = re.compile(
    r"^\s*(?:[-–—|•\[\]]*\s*)?(\d{1,4})(?:\s*[-–—|•\[\]]*)\s*$"
)
_RUNNING_HEADER_NUM_FIRST_RE = re.compile(
    r"^\s*(\d{1,4})\s+([A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u1E00-\u1EFF][^\n.!?;=]{1,65})\s*$"
)
_RUNNING_HEADER_NUM_LAST_RE = re.compile(
    r"^\s*([A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u1E00-\u1EFF][^\n.!?;=]{1,65}?)\s+(\d{1,4})\s*$"
)
_SINGLE_LETTER_HEADER_RE = re.compile(r"^\s*[A-Z]\s*$")
_MATH_OR_LIST_PREV_RE = re.compile(r"(?:[,=:+\-*/([{\d]|\b(?:is|are|equals|là|bằng))\s*$", re.IGNORECASE)
_MATH_OR_LIST_NEXT_RE = re.compile(r"^\s*[,=:+\-*/)\]}]")
_TYPO_QUOTE_DASH_MAP = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "–": "-", "—": "-", "−": "-",
})
_CLOSING_PAGE_REF_LINE_RE = re.compile(
    r"^\((?:pp?\.\s*)?\d{1,4}(?:\s*[-–—,]\s*\d{1,4})*\)$",
    re.IGNORECASE,
)
_CITED_SENTENCE_END_RE = re.compile(r"[.!?]\s*\([^()\n]{1,40}\)\s*$")
_GLOSSARY_REF_END_RE = re.compile(
    r"(?<!\S|\w)\((?:pp?\.\s*)?\d{1,4}(?:\s*[-–—,]\s*\d{1,4})*\)\s*$"
    r"|(?<=\s)\((?:pp?\.\s*)?\d{1,4}(?:\s*[-–—,]\s*\d{1,4})*\)\s*$",
    re.IGNORECASE,
)
_NON_GLOSSARY_BEFORE_PAREN_RE = re.compile(
    r"(?:[=+\-*/×÷]|\b(?:n|step|eq\.?|equation|formula|fig\.?|figure|table|section|sec\.?|appendix|hypothesis))\s*$",
    re.IGNORECASE,
)
_CONTINUATION_AFTER_PAREN_RE = re.compile(
    r"^(?:(?:and|or|but|is|are|was|were|be|been|being|do|does|did|have|has|had|"
    r"can|could|may|might|must|shall|should|will|would|shows|gives|yields|"
    r"of|by|to|in|on|at|for|with|from|"
    r"that|which|who|whom|whose|where|when|while|because|since|so|then|than|as|into|onto|upon|"
    r"divided|dividing|plus|minus|times|equals)\b|[,.;:)\]])",
    re.IGNORECASE,
)


def _artifact_drop_mask(raw_lines: list[str], page_num: Optional[int] = None) -> list[bool]:
    """Identify isolated PDF page-number and running-header/footer line indices without cascading into prose."""
    n_lines = len(raw_lines)
    nonempty_indices = [idx for idx, ln in enumerate(raw_lines) if ln.strip()]
    prev_nonempty_idx: dict[int, Optional[int]] = {}
    next_nonempty_idx: dict[int, Optional[int]] = {}
    last_ne: Optional[int] = None
    for idx in range(n_lines):
        prev_nonempty_idx[idx] = last_ne
        if raw_lines[idx].strip():
            last_ne = idx
    next_ne: Optional[int] = None
    for idx in range(n_lines - 1, -1, -1):
        next_nonempty_idx[idx] = next_ne
        if raw_lines[idx].strip():
            next_ne = idx

    drop = [False] * n_lines
    pass1_bare_drop = [False] * n_lines
    for idx in nonempty_indices:
        s = raw_lines[idx].strip()
        if _PAGE_LABEL_LINE_RE.match(s):
            drop[idx] = True
            pass1_bare_drop[idx] = True
            continue
        p_idx = prev_nonempty_idx[idx]
        n_idx = next_nonempty_idx[idx]
        prev_s = raw_lines[p_idx].strip() if p_idx is not None else ""
        next_s = raw_lines[n_idx].strip() if n_idx is not None else ""
        has_blank_neighbor = (
            idx == 0
            or idx == n_lines - 1
            or (p_idx is not None and idx - p_idx > 1)
            or (n_idx is not None and n_idx - idx > 1)
        )

        m_bare = _BARE_PAGE_NUM_LINE_RE.match(s)
        if m_bare:
            digits = int(m_bare.group(1))
            if (
                not (prev_s and _MATH_OR_LIST_PREV_RE.search(prev_s))
                and not (next_s and _MATH_OR_LIST_NEXT_RE.match(next_s))
                and not (prev_s and _BARE_PAGE_NUM_LINE_RE.match(prev_s))
                and not (next_s and _BARE_PAGE_NUM_LINE_RE.match(next_s))
            ):
                prose_bridge = (
                    bool(prev_s and next_s)
                    and len(re.findall(r"[A-Za-zÀ-ỹ]{2,}", prev_s)) >= 1
                    and len(re.findall(r"[A-Za-zÀ-ỹ]{2,}", next_s)) >= 2
                )
                if (page_num is not None and digits == int(page_num)) or has_blank_neighbor or prose_bridge:
                    drop[idx] = True
                    pass1_bare_drop[idx] = True
                    continue

        m_hdr1 = _RUNNING_HEADER_NUM_FIRST_RE.match(s)
        m_hdr2 = _RUNNING_HEADER_NUM_LAST_RE.match(s)
        if (m_hdr1 or m_hdr2) and not re.match(r"^\s*\d+[.)]", s):
            num_val = int(m_hdr1.group(1) if m_hdr1 else m_hdr2.group(2))
            hdr_words = (m_hdr1.group(2) if m_hdr1 else m_hdr2.group(1)).strip()
            looks_like_data_stmt = bool(
                re.search(r"(?:=|equals|is|are|bằng|là|gồm|có)\s*$", hdr_words, re.I)
                or re.search(r"\b(?:values|scores|items|giá\s+trị|quan\s+sát)\b", hdr_words, re.I)
            )
            if not looks_like_data_stmt and (
                (page_num is not None and num_val == int(page_num))
                or has_blank_neighbor
                or (prev_s and prev_s[-1] not in ".!?:")
            ):
                drop[idx] = True
                continue

        if _SINGLE_LETTER_HEADER_RE.match(s):
            interrupted_prose = (
                bool(prev_s and next_s)
                and prev_s[-1] not in ".!?:=,)"
                and bool(next_s)
                and next_s[0].islower()
            )
            if has_blank_neighbor or interrupted_prose:
                drop[idx] = True
                continue

    # Second pass: drop at most a single short running guideword immediately following a Pass-1 bare page number
    # or page label when it sits right inside an interrupted prose sentence (never cascading across lines).
    pass1_drop = list(drop)
    for pos, idx in enumerate(nonempty_indices):
        if pass1_drop[idx]:
            continue
        if pos == 0 or not pass1_bare_drop[nonempty_indices[pos - 1]]:
            continue
        s = raw_lines[idx].strip()
        if len(s) > 40 or any(ch in s for ch in ".!?:;="):
            continue
        if re.search(r"\b(?:is|are|was|were|means|denotes|là|bằng|gồm)\b", s, re.IGNORECASE):
            continue
        before_idx = next((nonempty_indices[j] for j in range(pos - 1, -1, -1) if not pass1_drop[nonempty_indices[j]]), None)
        after_idx = next((nonempty_indices[j] for j in range(pos + 1, len(nonempty_indices)) if not pass1_drop[nonempty_indices[j]]), None)
        if before_idx is not None and after_idx is not None:
            before_s = raw_lines[before_idx].strip()
            after_s = raw_lines[after_idx].strip()
            if before_s and before_s[-1] not in ".!?:=,)" and after_s and after_s[0].islower():
                drop[idx] = True
    return drop


def strip_page_artifact_lines(text: str, page_num: Optional[int] = None) -> str:
    """Remove isolated PDF page-number and running-header/footer lines without touching math data."""
    if not text:
        return ""
    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = norm_text.split("\n")
    drop = _artifact_drop_mask(raw_lines, page_num=page_num)
    kept = [ln for idx, ln in enumerate(raw_lines) if not drop[idx]]
    return "\n".join(kept).strip()


def _normalize_soft_hyphens_and_spaces(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"(?<=[A-Za-zÀ-ỹ])\u00ad\s*\n\s*(?=[a-zà-ỹ])", "", text)
    out = re.sub(r"(?<=[A-Za-zÀ-ỹ])\u00ad\s+(?=[a-zà-ỹ])", "", out)
    out = out.replace("\u00ad", "")
    out = re.sub(r"(?<=[A-Za-zÀ-ỹ]{2})-\s*\n\s*(?=[a-zà-ỹ]{2})", "", out)
    out = re.sub(r"[\u00a0\u2000-\u200b]+", " ", out)
    return out


def _prev_ends_glossary_entry(prev: str, next_ln: str) -> bool:
    if not prev or not next_ln:
        return False
    if _CITED_SENTENCE_END_RE.search(prev):
        return True
    m_ref = _GLOSSARY_REF_END_RE.search(prev)
    if not m_ref or len(prev) < 20:
        return False
    prefix = prev[:m_ref.start()].strip()
    if _NON_GLOSSARY_BEFORE_PAREN_RE.search(prefix):
        return False
    if _CONTINUATION_AFTER_PAREN_RE.match(next_ln):
        return False
    return True


def _normalize_pdf_column_text(raw_text: str, page_num: Optional[int] = None) -> str:
    """Join wrapped PDF prose lines and column-split continuations while keeping paragraph/list hazards."""
    cleaned = strip_source_review_banner(raw_text or "")
    cleaned = strip_page_artifact_lines(cleaned, page_num=page_num)
    if not cleaned:
        return ""
    cleaned = _normalize_soft_hyphens_and_spaces(cleaned)

    lines = cleaned.split("\n")
    out: list[str] = []
    pending_blanks = 0
    structural_next_re = re.compile(
        r"^(?:#{1,6}\s+|[-•*▪▫]\s+|\d+[.)]\s+(?:[A-ZÀ-Ỹ][a-zà-ỹ]+\b|Compute|Calculate|Find|Prove|Show|Suppose|Tính|Tìm|Chứng\s+minh|Giả\s+sử)\b)"
    )
    continuation_upper_prev_re = re.compile(
        r"(?:,|\b(?:all|the|a|an|of|by|in|on|for|to|with|from|and|or|into|của|các|mọi|bằng|cho|và|hoặc|trong|từ))\s*$",
        re.IGNORECASE,
    )
    sense_continuation_re = re.compile(r"^\d{1,2}\.\s+")

    for raw_ln in lines:
        ln = re.sub(r"\s+", " ", raw_ln).strip()
        if not ln:
            if out:
                pending_blanks += 1
            continue
        if not out:
            out.append(ln)
            pending_blanks = 0
            continue

        prev = out[-1]
        if _CLOSING_PAGE_REF_LINE_RE.match(ln):
            out[-1] = f"{prev} {ln}"
            pending_blanks = 0
            continue

        prev_ends_sentence = bool(prev) and prev[-1] in ".!?"
        prev_ends_colon = bool(prev) and prev[-1] == ":"
        prev_ends_entry = prev_ends_sentence or _prev_ends_glossary_entry(prev, ln)
        next_is_struct = bool(structural_next_re.match(ln))
        next_is_heading = prev.startswith("#")

        if pending_blanks == 0:
            if not prev_ends_entry and not prev_ends_colon and not next_is_struct and not next_is_heading:
                out[-1] = f"{prev} {ln}"
            else:
                out.append(ln)
        else:
            # Column break / paragraph gap: join only when left clause is incomplete and right continues it,
            # or when a numbered dictionary sense (`2. (in statistics)...`) follows inside the same entry.
            is_col_continuation = (
                not prev_ends_entry
                and not prev_ends_colon
                and not next_is_struct
                and not next_is_heading
                and (
                    ln[0].islower()
                    or ln[0] in "(,;[%0123456789"
                    or bool(continuation_upper_prev_re.search(prev))
                )
            )
            is_sense_continuation = (
                bool(sense_continuation_re.match(ln))
                and not next_is_struct
                and _TOPIC_MEAN_POSITIVE_RE.search(prev) is not None
            )
            if is_col_continuation:
                out[-1] = f"{prev} {ln}"
            elif is_sense_continuation:
                out.append(ln)
            else:
                out.append("")
                out.append(ln)
        pending_blanks = 0

    return "\n".join(out).strip()


def _build_raw_norm_char_map(
    raw_text: str,
    page_num: Optional[int] = None,
) -> tuple[str, list[tuple[int, int]]]:
    """Build casefolded/whitespace-collapsed text alongside exact (start, end) offsets in raw_text."""
    if not raw_text:
        return "", []
    line_ranges: list[tuple[int, int]] = []
    line_texts: list[str] = []
    pos = 0
    n = len(raw_text)
    while pos <= n:
        nl = pos
        while nl < n and raw_text[nl] not in "\r\n":
            nl += 1
        line_ranges.append((pos, nl))
        line_texts.append(raw_text[pos:nl])
        if nl >= n:
            break
        if raw_text[nl] == "\r" and nl + 1 < n and raw_text[nl + 1] == "\n":
            pos = nl + 2
        else:
            pos = nl + 1
    drop_lines = _artifact_drop_mask(line_texts, page_num=page_num)
    in_dropped = [False] * n
    for is_drop, (ls, le) in zip(drop_lines, line_ranges):
        if is_drop:
            for k in range(ls, le):
                in_dropped[k] = True

    norm_chars: list[str] = []
    char_spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if in_dropped[i] or raw_text[i].isspace():
            j = i
            while j < n and (in_dropped[j] or raw_text[j].isspace()):
                j += 1
            if norm_chars and norm_chars[-1] != " ":
                norm_chars.append(" ")
                char_spans.append((i, j))
            i = j
            continue
        if raw_text[i] == "\u00ad":
            j = i + 1
            if j < n and raw_text[j] in " \t\r\n\xa0\u2000\u2001\u2002\u2003\u2009":
                k = j
                has_nl = False
                while k < n and raw_text[k].isspace():
                    if raw_text[k] in "\r\n":
                        has_nl = True
                    k += 1
                if has_nl or (i > 0 and raw_text[i - 1].isalpha() and k < n and raw_text[k].islower()):
                    i = k
                    continue
            i += 1
            continue
        if raw_text[i] == "-" and i >= 2 and re.fullmatch(r"[A-Za-zÀ-ỹ]{2}", raw_text[i - 2:i] or ""):
            j = i + 1
            while j < n and raw_text[j] in " \t":
                j += 1
            if j < n and raw_text[j] in "\r\n":
                if raw_text[j] == "\r" and j + 1 < n and raw_text[j + 1] == "\n":
                    j += 2
                else:
                    j += 1
                while j < n and raw_text[j] in " \t":
                    j += 1
                if j + 1 < n and not in_dropped[j] and re.fullmatch(r"[a-zà-ỹ]{2}", raw_text[j:j + 2]):
                    i = j
                    continue
        if raw_text[i] == "&":
            m_ent = re.match(r"&(?:[a-zA-Z]{2,12}|#\d+|#x[0-9a-fA-F]+);", raw_text[i:i + 16])
            if m_ent:
                ent_raw = m_ent.group(0)
                unesc_ent = html.unescape(ent_raw)
                if unesc_ent != ent_raw:
                    if unesc_ent.isspace():
                        if norm_chars and norm_chars[-1] != " ":
                            norm_chars.append(" ")
                            char_spans.append((i, i + len(ent_raw)))
                    else:
                        decoded = unicodedata.normalize("NFC", unesc_ent).translate(_TYPO_QUOTE_DASH_MAP).casefold()
                        for fc in decoded:
                            norm_chars.append(fc)
                            char_spans.append((i, i + len(ent_raw)))
                    i += len(ent_raw)
                    continue
        cluster_end = i + 1
        while cluster_end < n and not in_dropped[cluster_end] and unicodedata.combining(raw_text[cluster_end]):
            cluster_end += 1
        mapped = unicodedata.normalize("NFC", raw_text[i:cluster_end]).translate(_TYPO_QUOTE_DASH_MAP).casefold()
        for fc in mapped:
            norm_chars.append(fc)
            char_spans.append((i, cluster_end))
        i = cluster_end
    while norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        char_spans.pop()
    return "".join(norm_chars), char_spans


def find_quote_spans_in_raw(
    raw_text: str,
    quote: str,
    *,
    page_num: Optional[int] = None,
) -> list[tuple[int, int]]:
    """Find all contiguous raw (start, end) character spans matching quote modulo PDF wraps and artifacts."""
    if not raw_text or not quote:
        return []
    if ("..." in quote or "\u2026" in quote) and ("..." not in raw_text and "\u2026" not in raw_text):
        return []
    norm_raw, char_spans = _build_raw_norm_char_map(raw_text, page_num=page_num)
    norm_q, _ = _build_raw_norm_char_map(quote, page_num=page_num)
    if not norm_raw or not norm_q:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = norm_raw.find(norm_q, start)
        if idx == -1:
            break
        raw_start = char_spans[idx][0]
        raw_end = char_spans[idx + len(norm_q) - 1][1]
        spans.append((raw_start, raw_end))
        start = idx + 1
    return spans


def find_quote_span_in_raw(
    raw_text: str,
    quote: str,
    *,
    page_num: Optional[int] = None,
) -> Optional[tuple[int, int]]:
    """Return the first raw (start, end) character span matching quote, or None."""
    spans = find_quote_spans_in_raw(raw_text, quote, page_num=page_num)
    return spans[0] if spans else None


def stitch_same_page_chunks(
    context_passages: Optional[list[dict[str, Any]]],
    doc_id: Optional[int],
    page_num: int,
    *,
    use_safe_text: bool = False,
    material_id: Optional[str] = None,
    is_private: Optional[bool] = None,
) -> tuple[str, list[tuple[int, int, dict[str, Any]]], list[dict[str, Any]]]:
    """Reconstruct contiguous text across consecutive chunks on the same verified source and page."""
    if not context_passages:
        return "", [], []
    target_mat = str(material_id or "").strip() or None
    if is_private is None and (target_mat is not None or doc_id is not None):
        target_priv: Optional[bool] = target_mat is not None
    else:
        target_priv = is_private

    seen_keys: set[tuple[bool, Optional[str], Optional[int], int, int]] = set()
    page_chunks: list[dict[str, Any]] = []
    anchor_passage: Optional[dict[str, Any]] = None
    for pas in context_passages:
        if not isinstance(pas, dict):
            continue
        p_page = _passage_page_num(pas)
        if p_page is None or p_page != int(page_num):
            continue
        p_priv = _passage_is_private(pas)
        p_mat = _passage_material_id(pas)
        p_did = _passage_doc_id(pas)
        if p_did == -1:
            continue
        if target_priv is not None and p_priv != bool(target_priv):
            continue
        if target_mat is not None and p_mat != target_mat:
            continue
        if target_priv is True and not p_mat:
            continue
        if doc_id is not None:
            if p_priv or p_did is None or p_did != int(doc_id):
                continue
        if anchor_passage is None:
            anchor_passage = pas
        elif not _same_source_scope(anchor_passage, pas):
            continue
        try:
            cid = int(pas["chunk_id"])
        except (KeyError, TypeError, ValueError):
            continue
        dedup_key = (p_priv, p_mat, p_did, p_page, cid)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        page_chunks.append(pas)

    if len(page_chunks) <= 1:
        if not page_chunks:
            return "", [], []
        txt = str(page_chunks[0].get("safe_text") if use_safe_text else (page_chunks[0].get("text") or page_chunks[0].get("safe_text")) or "")
        return txt, [(0, len(txt), page_chunks[0])], page_chunks

    page_chunks.sort(key=lambda p: (int(p.get("chunk_index", 0) or 0), int(p["chunk_id"])))
    stitched = ""
    spans: list[tuple[int, int, dict[str, Any]]] = []
    for idx, pas in enumerate(page_chunks):
        raw = str(pas.get("safe_text") if use_safe_text else (pas.get("text") or pas.get("safe_text")) or "")
        if idx == 0:
            stitched = raw
            spans.append((0, len(raw), pas))
            continue
        max_ov = min(len(stitched), len(raw), 500)
        overlap = 0
        for cand_len in range(max_ov, 11, -1):
            if stitched.endswith(raw[:cand_len]):
                overlap = cand_len
                break
        if overlap > 0:
            chunk_start = len(stitched) - overlap
            stitched += raw[overlap:]
        else:
            if stitched and not stitched.endswith("\n"):
                stitched += "\n"
            chunk_start = len(stitched)
            stitched += raw
        spans.append((chunk_start, len(stitched), pas))
    return stitched, spans, page_chunks


def prioritize_page_passages_for_topic(
    all_page: list[dict[str, Any]],
    topic: Optional[str],
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Select up to `limit` same-page chunks prioritizing topic/sample-mean matches in page order."""
    if not all_page or limit <= 0:
        return []
    if len(all_page) <= limit or not isinstance(topic, str) or not topic.strip():
        return list(all_page[:limit])

    is_mean_topic = topic_matches_sample_mean(topic)
    from backend.bilingual_terms import expand_bilingual_query_terms

    terms = [
        t.casefold()
        for t in dict.fromkeys([topic.strip(), *expand_bilingual_query_terms(topic.strip())])
        if len(t.strip()) >= 2
    ]
    scored: list[tuple[int, int]] = []
    for idx, pas in enumerate(all_page):
        raw = _passage_text_for_eval(pas)
        pnum = int(pas.get("page_num", 1) or 1)
        norm = _normalize_pdf_column_text(raw, page_num=pnum)
        folded = _norm_ws(norm or raw)
        score = 0
        if is_mean_topic:
            if _has_mean_formula_components(norm):
                score += 100
            elif _has_mean_operation_only(norm):
                score += 60
        for term in terms:
            if term in folded:
                score += 10
        scored.append((score, idx))

    if all(s == 0 for s, _ in scored):
        return list(all_page[:limit])
    top_indices = sorted(
        [idx for _s, idx in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]]
    )
    return [all_page[idx] for idx in top_indices]


def _has_mean_formula_components(text: str) -> bool:
    clean = _NON_ARITHMETIC_MEAN_RE.sub(" ", unicodedata.normalize("NFC", text))
    has_subj = bool(_RULE_SUBJECT_RE.search(clean) or _DIRECTIVE_LEADING_MEAN_RE.search(clean))
    if not has_subj:
        return False
    has_en = bool(_EN_SUM_CLAUSE_RE.search(clean) and _EN_DIV_COUNT_RE.search(clean))
    has_vi = bool(_VI_SUM_CLAUSE_RE.search(clean) and _VI_DIV_COUNT_RE.search(clean))
    return has_en or has_vi


def _has_mean_operation_only(text: str) -> bool:
    clean = _NON_ARITHMETIC_MEAN_RE.sub(" ", unicodedata.normalize("NFC", text))
    has_en = bool(_EN_SUM_CLAUSE_RE.search(clean) and _EN_DIV_COUNT_RE.search(clean))
    has_vi = bool(_VI_SUM_CLAUSE_RE.search(clean) and _VI_DIV_COUNT_RE.search(clean))
    return has_en or has_vi


def _span_has_hazard(text: str) -> bool:
    if not text:
        return False
    return bool(
        _UNTRUSTED_RE.search(text)
        or _SPAN_EXERCISE_OR_UNTRUSTED_RE.search(text)
        or _WRONG_OR_NEGATED_RE.search(text)
        or _CORRECTION_RE.search(text)
        or _MEAN_EXCEPTION_OR_CAVEAT_RE.search(text)
        or _MEAN_UNCERTAIN_RULE_RE.search(text)
        or _MEAN_NEGATION_OR_HYPOTHETICAL_RE.search(text)
        or _MEAN_TAMPERED_OP_RE.search(text)
    )


def _split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentence spans without breaking abbreviations, sense numbers, or decimal numbers."""
    if not text:
        return []
    spans: list[tuple[int, int, str]] = []
    seg_start = 0
    for m in re.finditer(r"[.!?]+(?:\s*\((?:pp?\.\s*)?\d{1,4}(?:\s*[-–—,]\s*\d{1,4})*\))?(?=\s|$)|\n+", text):
        tok = m.group(0)
        if tok.startswith("."):
            prefix = text[max(0, m.start() - 18):m.start()]
            if _ABBREV_PREFIX_RE.search(prefix):
                continue
        seg = text[seg_start:m.start()].strip()
        if seg:
            spans.append((seg_start, m.start(), seg))
        seg_start = m.end()
    tail = text[seg_start:].strip()
    if tail:
        spans.append((seg_start, len(text), tail))
    return spans


_FORWARD_HAZARD_RE = re.compile(
    r"\b(?:"
    r"suppose|assuming|let\s+us\s+assume|imagine|hypothetically|counterexample|misconception|"
    r"wrong|incorrect|false|do\s+not\s+(?:apply|use)|never\s+(?:apply|use)|"
    r"following\s+(?:definition|rule|formula|statement)|below|"
    r"giả\s+sử|giả\s+định|tạm\s+cho|phản\s+ví\s+dụ|ngộ\s+nhận|sai\s+lầm|"
    r"(?:định\s+nghĩa|quy\s+tắc|công\s+thức)\s+(?:sau|dưới\s+đây|bên\s+dưới)"
    r")\b",
    re.IGNORECASE,
)
_IMMEDIATE_FOLLOWUP_HAZARD_REF_RE = re.compile(
    r"^\s*(?:it\b|this\b|that\s+(?:definition|rule|formula|method|statement|claim|value|equation|is|was|does|can|cannot|will)\b|"
    r"they\b|however\b|nevertheless\b|although\b|except\b|unless\b|only\s+(?:if|when)\b|"
    r"note\s*:|warning\b|caution\b|erratum\b|correction\b|"
    r"nó\b|điều\s+này\b|quy\s+tắc\s+này\b|định\s+nghĩa\s+này\b|công\s+thức\s+này\b|"
    r"tuy\s+nhiên\b|nhưng\b|ngoại\s+trừ\b|trừ\s+khi\b|chỉ\s+(?:khi|đúng)\b|lưu\s+ý|chú\s+ý|cảnh\s+báo|đính\s+chính)",
    re.IGNORECASE,
)


_NON_MEAN_CENTRAL_TENDENCY_CLAUSE_RE = re.compile(
    r"(?:\bmedian\b[^.!?;]{0,30}\bmiddle\s+(?:value|score|number)\b"
    r"|\bmode\b[^.!?;]{0,30}\bmost\s+frequent(?:ly)?\b"
    r"|\b(?:trung\s+vị)\b[^.!?;]{0,30}\bgiá\s+trị\s+ở\s+giữa\b"
    r"|\b(?:mốt|mode)\b[^.!?;]{0,30}\btần\s+suất\s+lớn\s+nhất\b)",
    re.IGNORECASE,
)


def _sentence_hazard(sent: str) -> bool:
    tamper_text = _NON_MEAN_CENTRAL_TENDENCY_CLAUSE_RE.sub(" ", sent or "")
    return bool(
        _WRONG_OR_NEGATED_RE.search(sent)
        or _CORRECTION_RE.search(sent)
        or _MEAN_EXCEPTION_OR_CAVEAT_RE.search(sent)
        or _MEAN_UNCERTAIN_RULE_RE.search(sent)
        or _MEAN_NEGATION_OR_HYPOTHETICAL_RE.search(sent)
        or _MEAN_TAMPERED_OP_RE.search(tamper_text)
    )


def _context_disqualifies_mean(
    chunk_text: str,
    rule_start: int,
    rule_end: int,
    context_passages: Optional[list[dict[str, Any]]],
    current_page: int,
    *,
    current_doc_id: Optional[int] = None,
    source_passage: Optional[dict[str, Any]] = None,
) -> bool:
    """Reject if rule sentence, adjacent rule context, or sibling page chunks contradict/refute/hypothesize it."""
    spans = _split_sentences(chunk_text)
    rule_indices = [
        idx for idx, (s0, s1, _) in enumerate(spans)
        if not (s1 <= rule_start or s0 >= rule_end)
    ]

    # 1. Check immediate predecessor (forward hypothetical/negation lead-in) and immediate follower (caveat/deictic)
    for r_idx in rule_indices:
        if r_idx - 1 >= 0:
            prev_s = spans[r_idx - 1][2]
            gap_prev = chunk_text[spans[r_idx - 1][1]:spans[r_idx][0]]
            crosses_para = "\n\n" in gap_prev
            if (not crosses_para or prev_s.rstrip().endswith(":") or _FORWARD_HAZARD_RE.search(prev_s)) and (
                _FORWARD_HAZARD_RE.search(prev_s)
                and (_sentence_hazard(prev_s) or _MEAN_NEGATION_OR_HYPOTHETICAL_RE.search(prev_s))
            ):
                return True
        if r_idx + 1 < len(spans):
            next_s = spans[r_idx + 1][2]
            if "\n\n" not in chunk_text[spans[r_idx][1]:spans[r_idx + 1][0]]:
                if _IMMEDIATE_FOLLOWUP_HAZARD_REF_RE.search(next_s) and _sentence_hazard(next_s):
                    return True

    # 2. Scan all sentences across the chunk and same-source same-page sibling passages for hazards
    anchor = source_passage if isinstance(source_passage, dict) else {"doc_id": current_doc_id, "page_num": current_page}
    texts_to_scan = [chunk_text]
    for pas in context_passages or ():
        if not isinstance(pas, dict):
            continue
        if not _same_source_page_scope(anchor, pas, target_page=current_page):
            continue
        p_txt = _normalize_pdf_column_text(_passage_text_for_eval(pas), page_num=current_page)
        if p_txt and p_txt != chunk_text:
            texts_to_scan.append(p_txt)

    for full_text in texts_to_scan:
        if _UNTRUSTED_RE.search(full_text):
            return True
        for _, _, sent in _split_sentences(full_text):
            if _UNTRUSTED_RE.search(sent):
                return True
            clean_sent = _NON_ARITHMETIC_MEAN_RE.sub(" ", sent)
            if _MEAN_CONTEXT_REF_RE.search(clean_sent) and _sentence_hazard(clean_sent):
                return True
    return False


_DICTIONARY_MEAN_HEADWORD_RE = re.compile(
    r"^\s*(?:\d+[.)]\s*)?(?:the\s+)?(?:sample\s+mean|arithmetic\s+(?:mean|average)|mean|"
    r"trung\s+bình\s+mẫu|trung\s+bình\s+cộng)\b",
    re.IGNORECASE,
)


def _chunk_contains_normalized_span(
    passage: dict[str, Any],
    quote: str,
    *,
    page_num: Optional[int] = None,
) -> bool:
    """Return True only when the single passage itself contains the full contiguous quote span."""
    if not isinstance(passage, dict) or not isinstance(quote, str) or not quote.strip():
        return False
    raw_text = _passage_text_for_eval(passage)
    if not raw_text.strip():
        return False
    safe_text = str(passage.get("safe_text") or "")
    eff_page = page_num if page_num is not None else _passage_page_num(passage)
    candidates = [raw_text]
    if safe_text.strip() and safe_text != raw_text:
        candidates.append(safe_text)

    from backend.practice import PracticeService

    for txt in candidates:
        if ("..." in quote or "\u2026" in quote) and ("..." not in txt and "\u2026" not in txt):
            return False
        if find_quote_spans_in_raw(txt, quote, page_num=eff_page):
            continue
        if PracticeService.extract_supporting_evidence(txt, quote):
            continue
        return False
    return True


def _extract_candidates_from_normalized_text(
    norm_text: str,
    context_passages: Optional[list[dict[str, Any]]],
    page_num: int,
    doc_id: Optional[int],
    *,
    source_passage: Optional[dict[str, Any]] = None,
) -> list[tuple[int, int, str]]:
    """Extract all valid sample-mean rule spans from normalized text, rejecting disqualified context."""
    spans = _split_sentences(norm_text)
    if not spans:
        return []

    raw_matches: list[tuple[int, int, str]] = []
    for idx, (s_start, s_end, sent) in enumerate(spans):
        cand_start, cand_end, cand = s_start, s_end, sent
        if not _has_mean_formula_components(cand):
            matched_window = False
            # Case A: Short headword / intro sentence immediately preceding the formula sentence.
            if (
                idx + 1 < len(spans)
                and len(sent.strip()) <= 180
                and "\n\n" not in norm_text[s_end:spans[idx + 1][0]]
                and _TOPIC_MEAN_POSITIVE_RE.search(_NON_ARITHMETIC_MEAN_RE.sub(" ", sent))
                and not _span_has_hazard(sent)
            ):
                nxt_start, nxt_end, nxt_sent = spans[idx + 1]
                if not _CROSS_REF_SENTENCE_RE.match(nxt_sent):
                    cand_start, cand_end = s_start, nxt_end
                    cand = norm_text[cand_start:cand_end].strip()
                    matched_window = _has_mean_formula_components(cand)
            # Case B: Multi-sense dictionary entry (`mean 1. ... 2. (in statistics) ... sum ... dividing ...`).
            if (
                not matched_window
                and _has_mean_operation_only(sent)
                and not _NON_ARITHMETIC_MEAN_RE.search(sent)
                and not _CROSS_REF_SENTENCE_RE.match(sent)
            ):
                for back in range(1, min(5, idx + 1)):
                    head_start, _head_end, head_sent = spans[idx - back]
                    if "\n\n" in norm_text[head_start:s_start]:
                        break
                    if _DICTIONARY_MEAN_HEADWORD_RE.match(head_sent):
                        joined = norm_text[head_start:s_end].strip()
                        if 20 <= len(joined) <= 600 and _has_mean_formula_components(joined):
                            cand_start, cand_end, cand = head_start, s_end, joined
                            matched_window = True
                        break
            if not matched_window:
                continue
        else:
            # Normalize trailing punctuation only if sentence ended cleanly inside norm_text
            cand = norm_text[cand_start:cand_end].strip()

        if len(cand) < 20 or len(cand) > 600:
            continue
        if _span_has_hazard(cand):
            return []
        if _context_disqualifies_mean(
            norm_text,
            cand_start,
            cand_end,
            context_passages,
            page_num,
            current_doc_id=doc_id,
            source_passage=source_passage,
        ):
            return []
        raw_matches.append((cand_start, cand_end, cand))

    # Deduplicate while preserving preference: <=240 chars first, shortest clean rule first
    seen_norm: set[str] = set()
    unique: list[tuple[int, int, str]] = []
    for item in raw_matches:
        key = _norm_ws(item[2])
        if key not in seen_norm:
            seen_norm.add(key)
            unique.append(item)
    unique.sort(key=lambda it: (0 if len(it[2]) <= 240 else 1, len(it[2]), it[0]))
    return unique


def _extract_sample_mean_rule_candidates(
    passage: dict[str, Any],
    *,
    context_passages: Optional[list[dict[str, Any]]] = None,
    searcher: Any = None,
    document_lookup: Any = None,
) -> Optional[tuple[list[str], dict[str, Any], str]]:
    """Extract verified sample-mean rule candidate quotes strictly contained inside `passage`."""
    ok, _, binding = inspect_passage_review_binding(
        passage,
        searcher=searcher,
        document_lookup=document_lookup,
    )
    if not ok:
        return None

    raw_text = _passage_text_for_eval(passage)
    page_num = int(binding.get("page_num", 1) or 1)
    doc_id = binding.get("doc_id")
    norm_text = _normalize_pdf_column_text(raw_text, page_num=page_num)
    if not norm_text:
        return None

    matched = _extract_candidates_from_normalized_text(
        norm_text,
        context_passages,
        page_num,
        int(doc_id) if doc_id is not None else None,
        source_passage=passage,
    )
    if not matched:
        return None

    # Never credit a chunk lacking the full normalized span inside that single chunk itself.
    contained_quotes = [
        m[2]
        for m in matched
        if _chunk_contains_normalized_span(passage, m[2], page_num=page_num)
    ]
    if not contained_quotes:
        return None
    return contained_quotes, binding, raw_text


def _extract_sample_mean_rule_evidence(
    passage: dict[str, Any],
    *,
    context_passages: Optional[list[dict[str, Any]]] = None,
    searcher: Any = None,
    document_lookup: Any = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Extract a contiguous verified sample-mean rule quote bound to reviewed chunk/version state."""
    res = _extract_sample_mean_rule_candidates(
        passage,
        context_passages=context_passages,
        searcher=searcher,
        document_lookup=document_lookup,
    )
    if res is None:
        return None
    quotes, binding, _ = res
    return quotes[0], binding


def diagnose_sample_mean_source_issue(
    passages: list[dict[str, Any]],
    *,
    topic: Optional[str] = None,
    explicit_topic: Optional[str] = None,
    context_passages: Optional[list[dict[str, Any]]] = None,
    searcher: Any = None,
    document_lookup: Any = None,
) -> Optional[str]:
    """Return a clear block reason if a sample-mean source was contradicted, hypothetical, or unverified."""
    if not passages or not topic_allows_sample_mean(topic, passages, explicit_topic=explicit_topic):
        return None
    scope_context = context_passages if context_passages is not None else passages
    saw_mean_candidate = False
    first_issue: Optional[str] = None

    for pas in passages:
        if not isinstance(pas, dict):
            continue
        raw_text = _passage_text_for_eval(pas)
        page_num = int(pas.get("page_num", 1) or 1)
        doc_id = pas.get("doc_id")
        body = _normalize_pdf_column_text(raw_text, page_num=page_num)
        spans = _split_sentences(body)
        has_mean_claim = any(
            _has_mean_formula_components(sent)
            or (
                idx + 1 < len(spans)
                and len(sent.strip()) <= 180
                and "\n\n" not in body[spans[idx][1]:spans[idx + 1][0]]
                and _TOPIC_MEAN_POSITIVE_RE.search(_NON_ARITHMETIC_MEAN_RE.sub(" ", sent))
                and _has_mean_formula_components(body[s_start:spans[idx + 1][1]].strip())
            )
            or (
                _has_mean_operation_only(sent)
                and not _NON_ARITHMETIC_MEAN_RE.search(sent)
                and any(
                    _DICTIONARY_MEAN_HEADWORD_RE.match(spans[idx - back][2])
                    and "\n\n" not in body[spans[idx - back][0]:s_start]
                    for back in range(1, min(3, idx + 1))
                )
            )
            for idx, (s_start, _s_end, sent) in enumerate(spans)
        )
        ok_bind, bind_reason, _ = inspect_passage_review_binding(
            pas, searcher=searcher, document_lookup=document_lookup
        )
        if not has_mean_claim:
            # Detect tampered/hypothetical mean definitions within mean-bearing sentences (avoid multi-topic false hits).
            if topic_matches_sample_mean(explicit_topic):
                for _s0, _s1, sent in spans:
                    if _RULE_SUBJECT_RE.search(_NON_ARITHMETIC_MEAN_RE.sub(" ", sent)) and (
                        _span_has_hazard(sent) or _MEAN_TAMPERED_OP_RE.search(sent)
                    ):
                        saw_mean_candidate = True
                        first_issue = first_issue or "hazardous_or_tampered_mean_rule"
                        break
            continue
        saw_mean_candidate = True
        if not ok_bind:
            first_issue = first_issue or (bind_reason or "unverified_source_binding")
            continue
        extracted = _extract_sample_mean_rule_candidates(
            pas,
            context_passages=scope_context,
            searcher=searcher,
            document_lookup=document_lookup,
        )
        if extracted is not None:
            return None
        for idx, (s_start, s_end, sent) in enumerate(spans):
            cand_start, cand_end, cand = s_start, s_end, sent
            if not _has_mean_formula_components(cand) and idx + 1 < len(spans):
                cand_start, cand_end = s_start, spans[idx + 1][1]
                cand = body[cand_start:cand_end].strip()
            if _has_mean_formula_components(cand):
                if _span_has_hazard(cand) or _context_disqualifies_mean(
                    body, cand_start, cand_end, scope_context, page_num,
                    current_doc_id=int(doc_id) if doc_id is not None else None,
                    source_passage=pas,
                ):
                    first_issue = first_issue or "contradicted_or_hypothetical_mean_source"
                    break

    if saw_mean_candidate and first_issue:
        return first_issue
    return None


def _source_number_tuples(source_text: str) -> set[tuple[str, ...]]:
    """Collect explicit numeric sequences in the source so fresh scenarios avoid repeating printed examples."""
    tokens = re.findall(r"-?\d+(?:\.\d+)?", source_text or "")
    tuples: set[tuple[str, ...]] = set()
    for size in (3, 4, 5):
        for i in range(0, max(0, len(tokens) - size + 1)):
            tuples.add(tuple(tokens[i:i + size]))
    return tuples


def _build_unique_choices(
    correct: Fraction,
    raw_distractors: list[Fraction],
    seed_bytes: bytes,
    preferred_slot: Optional[int] = None,
) -> Optional[tuple[dict[str, str], str, list[Fraction]]]:
    correct_text = _format_decimal(correct, max_places=2)
    if not correct_text:
        return None
    fallback_deltas = [
        Fraction(1), Fraction(-1), Fraction(2), Fraction(-2),
        Fraction(1, 2), Fraction(-1, 2), Fraction(3), Fraction(-3),
        Fraction(5, 2), Fraction(4),
    ]
    pool = list(raw_distractors) + [correct + d for d in fallback_deltas]

    chosen_texts: list[str] = []
    chosen_fracs: list[Fraction] = []
    seen_fracs = {correct}
    for cand in pool:
        if cand in seen_fracs:
            continue
        text = _format_decimal(cand, max_places=2)
        if not text:
            continue
        trial = [{"label": "X", "text": correct_text}] + [
            {"label": str(i), "text": t} for i, t in enumerate(chosen_texts + [text])
        ]
        if equivalent_choice_pair(trial) is not None or potential_choice_collision(trial):
            continue
        seen_fracs.add(cand)
        chosen_texts.append(text)
        chosen_fracs.append(cand)
        if len(chosen_texts) == 3:
            break
    if len(chosen_texts) != 3:
        return None

    slot = preferred_slot if preferred_slot is not None and 0 <= preferred_slot < 4 else (seed_bytes[0] % 4)
    options = list(chosen_texts)
    options.insert(slot, correct_text)
    choices_dict = dict(zip("ABCD", options))
    choice_items = [{"label": lbl, "text": txt} for lbl, txt in choices_dict.items()]
    if equivalent_choice_pair(choice_items) is not None or potential_choice_collision(choice_items):
        return None
    return choices_dict, "ABCD"[slot], chosen_fracs


def _scenario_for_type(reasoning_type: str, variant: int) -> Optional[dict[str, Any]]:
    """Deterministically generate clean, varied medium scenarios for any of the 5 reasoning types."""
    if reasoning_type == "direct":
        base = 11 + ((variant * 7) % 37)
        if variant % 5 == 4:
            base = -8 + ((variant * 3) % 15)
        n = 4 + (variant % 3)  # 4, 5, or 6 observations
        step = 2 + (variant % 4)
        offsets = {
            4: (-step, -1, 1, step + 4 if variant % 2 == 0 else step + 2),
            5: (-2 * step, -step, 0, step, 2 * step + (5 if variant % 2 == 0 else 0)),
            6: (-2 * step, -step, -1, 1, step, 2 * step + (3 if variant % 2 == 0 else 6)),
        }[n]
        vals = [Fraction(base + off) for off in offsets]
        if variant % 3 == 1:
            vals = [v + Fraction(1, 2) for v in vals]
        # Re-order non-monotonically so values are not trivial sorted runs.
        if len(vals) == 4:
            vals = [vals[1], vals[3], vals[0], vals[2]]
        elif len(vals) == 5:
            vals = [vals[2], vals[0], vals[4], vals[1], vals[3]]
        else:
            vals = [vals[3], vals[0], vals[5], vals[1], vals[4], vals[2]]
        total = sum(vals)
        mean = total / n
        if _format_decimal(mean, max_places=2) is None:
            return None
        vals_str = ", ".join(_format_decimal(v) or "" for v in vals)
        sum_expr = " + ".join(
            f"({s})" if v < 0 else s
            for v in vals
            for s in [_format_decimal(v) or "0"]
        )
        total_s = _format_decimal(total)
        mean_s = _format_decimal(mean)
        sorted_vals = sorted(vals)
        median = sorted_vals[n // 2] if n % 2 == 1 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
        distractors = [
            total / (n - 1),
            total / (n + 1),
            median,
            (vals[0] + vals[-1]) / 2,
            mean + Fraction(1),
            mean - Fraction(1),
        ]
        return {
            "reasoning_type": "direct",
            "tokens": tuple(_format_decimal(v) or "" for v in vals),
            "question": (
                f"Áp dụng quy tắc trung bình mẫu từ nguồn cho tập dữ liệu gồm {n} giá trị: "
                f"{vals_str}. Trung bình mẫu của tập dữ liệu này bằng bao nhiêu?"
            ),
            "explanation": (
                f"Theo quy tắc trong nguồn, trung bình mẫu bằng tổng tất cả các giá trị chia cho số lượng phần tử ({n}). "
                f"Tổng các giá trị là {sum_expr} = {total_s}. "
                f"Chia cho {n}, ta có trung bình mẫu = {total_s} / {n} = {mean_s}."
            ),
            "answer_frac": mean,
            "distractors": distractors,
        }

    if reasoning_type == "missing_element":
        n = 4 + (variant % 2)  # 4 or 5 observations
        mean = Fraction(12 + ((variant * 5) % 29))
        if variant % 4 == 2:
            mean += Fraction(1, 2)
        known = [
            mean - Fraction(3 + (variant % 4)),
            mean + Fraction(2 + ((variant * 2) % 5)),
            mean - Fraction(1 + (variant % 3)),
        ]
        if n == 5:
            known.append(mean + Fraction(4 + (variant % 3)))
        known_sum = sum(known)
        total = mean * n
        missing = total - known_sum
        if missing == mean or missing == known_sum / (n - 1):
            missing += Fraction(n)
            known[0] -= Fraction(n)
            known_sum = sum(known)
        known_str = ", ".join(_format_decimal(v) or "" for v in known)
        mean_s = _format_decimal(mean)
        total_s = _format_decimal(total)
        known_sum_s = _format_decimal(known_sum)
        ans_s = _format_decimal(missing)
        distractors = [
            known_sum / (n - 1),
            mean * (n - 1) - known_sum,
            known_sum - total,
            missing + Fraction(2),
            missing - Fraction(2),
        ]
        return {
            "reasoning_type": "missing_element",
            "tokens": tuple(_format_decimal(v) or "" for v in known + [mean]),
            "question": (
                f"Một mẫu gồm {n} quan sát có trung bình mẫu đúng bằng {mean_s}. "
                f"Biết {n - 1} giá trị đầu tiên lần lượt là {known_str}. "
                f"Giá trị của quan sát còn lại bằng bao nhiêu?"
            ),
            "explanation": (
                f"Từ công thức trung bình mẫu = tổng các giá trị / {n}, tổng của cả {n} quan sát là "
                f"{n} × {mean_s} = {total_s}. Tổng {n - 1} giá trị đã biết là {known_sum_s}. "
                f"Do đó, giá trị quan sát còn lại là {total_s} - {known_sum_s} = {ans_s}."
            ),
            "answer_frac": missing,
            "distractors": distractors,
        }

    if reasoning_type == "sample_update":
        if variant % 2 == 0:
            # Add one observation
            pairs = [(4, 5), (5, 6), (3, 4), (7, 8), (6, 7), (4, 5)]
            n1, n2 = pairs[(variant // 2) % len(pairs)]
            m1 = Fraction(10 + ((variant * 3) % 24))
            delta_unit = Fraction(1 + ((variant // 2) % 4)) * (Fraction(1) if (variant // 2) % 3 != 2 else Fraction(1, 2))
            if (variant // 2) % 2 == 1:
                delta_unit = -delta_unit
            # Choose x_new such that new_mean = m1 + delta_unit => s1 + x_new = n2 * (m1 + delta_unit)
            new_mean = m1 + delta_unit
            s1 = n1 * m1
            s2 = n2 * new_mean
            x_new = s2 - s1
            if _format_decimal(x_new) is None or _format_decimal(new_mean) is None:
                return None
            m1_s = _format_decimal(m1)
            x_new_s = _format_decimal(x_new)
            x_new_expr = f"({x_new_s})" if x_new < 0 else (x_new_s or "0")
            s1_s = _format_decimal(s1)
            s2_s = _format_decimal(s2)
            ans_s = _format_decimal(new_mean)
            return {
                "reasoning_type": "sample_update",
                "tokens": (str(n1), m1_s or "", x_new_s or ""),
                "question": (
                    f"Một mẫu ban đầu gồm {n1} giá trị có trung bình mẫu là {m1_s}. "
                    f"Khi thêm 1 giá trị mới bằng {x_new_s} vào mẫu, trung bình mẫu mới của cả {n2} giá trị bằng bao nhiêu?"
                ),
                "explanation": (
                    f"Tổng ban đầu của {n1} giá trị là {n1} × {m1_s} = {s1_s}. "
                    f"Khi thêm {x_new_s}, tổng mới là {s1_s} + {x_new_expr} = {s2_s} với số lượng phần tử là {n2}. "
                    f"Do đó, trung bình mẫu mới là {s2_s} / {n2} = {ans_s}."
                ),
                "answer_frac": new_mean,
                "distractors": [
                    (m1 + x_new) / 2,
                    s2 / n1,
                    (s1 - x_new) / n2,
                    new_mean + Fraction(1),
                    new_mean - Fraction(1),
                ],
            }
        # Replace one observation
        n = 4 + ((variant // 2) % 4)  # 4, 5, 6, 7
        m1 = Fraction(14 + ((variant * 5) % 25))
        step = Fraction(1 + ((variant // 2) % 4))
        shift = n * step * (Fraction(1) if (variant // 4) % 2 == 0 else Fraction(-1))
        x_old = Fraction(8 + (variant % 7))
        x_new = x_old + shift
        s1 = n * m1
        s2 = s1 - x_old + x_new
        new_mean = s2 / n
        if _format_decimal(new_mean) is None or _format_decimal(x_new) is None:
            return None
        m1_s = _format_decimal(m1)
        x_old_s = _format_decimal(x_old)
        x_new_s = _format_decimal(x_new)
        x_new_expr = f"({x_new_s})" if x_new < 0 else (x_new_s or "0")
        s1_s = _format_decimal(s1)
        s2_s = _format_decimal(s2)
        ans_s = _format_decimal(new_mean)
        return {
            "reasoning_type": "sample_update",
            "tokens": (str(n), m1_s or "", x_old_s or "", x_new_s or ""),
            "question": (
                f"Một mẫu gồm {n} quan sát có trung bình mẫu là {m1_s}. "
                f"Nếu thay thế một quan sát có giá trị {x_old_s} trong mẫu bằng giá trị mới {x_new_s}, "
                f"trung bình mẫu mới của mẫu này bằng bao nhiêu?"
            ),
            "explanation": (
                f"Tổng ban đầu của {n} quan sát là {n} × {m1_s} = {s1_s}. "
                f"Sau khi thay {x_old_s} bằng {x_new_s}, tổng mới là {s1_s} - {x_old_s} + {x_new_expr} = {s2_s}. "
                f"Chia cho số lượng không đổi {n}, trung bình mẫu mới là {s2_s} / {n} = {ans_s}."
            ),
            "answer_frac": new_mean,
            "distractors": [
                (m1 + x_new) / 2,
                (s1 + x_new) / (n + 1),
                (s1 - x_old - x_new) / n,
                new_mean + Fraction(2),
                new_mean - Fraction(2),
            ],
        }

    if reasoning_type == "group_combine":
        group_pairs = [(3, 5), (4, 6), (2, 6), (3, 7), (4, 8), (5, 3)]
        n1, n2 = group_pairs[variant % len(group_pairs)]
        n_total = n1 + n2
        m1 = Fraction(12 + ((variant * 4) % 23))
        gap_k = 1 + (variant % 3)
        # Choose m2 = m1 + (n1 + n2) * gap_step so combined mean is exact and != (m1+m2)/2
        gap_step = Fraction(gap_k) if variant % 2 == 0 else Fraction(gap_k * 2 - 1, 2)
        m2 = m1 + n_total * gap_step / Fraction(2 if n_total % 2 == 0 else 1)
        if m2 == m1:
            m2 += Fraction(n_total)
        s1 = n1 * m1
        s2 = n2 * m2
        s_tot = s1 + s2
        pooled = s_tot / n_total
        unweighted = (m1 + m2) / 2
        if pooled == unweighted or _format_decimal(pooled) is None or _format_decimal(m2) is None:
            return None
        m1_s = _format_decimal(m1)
        m2_s = _format_decimal(m2)
        s1_s = _format_decimal(s1)
        s2_s = _format_decimal(s2)
        s_tot_s = _format_decimal(s_tot)
        ans_s = _format_decimal(pooled)
        return {
            "reasoning_type": "group_combine",
            "tokens": (str(n1), m1_s or "", str(n2), m2_s or ""),
            "question": (
                f"Nhóm thứ nhất gồm {n1} giá trị có trung bình mẫu là {m1_s}; "
                f"nhóm thứ hai gồm {n2} giá trị có trung bình mẫu là {m2_s}. "
                f"Khi gộp cả hai nhóm thành một mẫu gồm {n_total} giá trị, trung bình mẫu chung bằng bao nhiêu?"
            ),
            "explanation": (
                f"Tổng giá trị nhóm thứ nhất là {n1} × {m1_s} = {s1_s}; "
                f"tổng giá trị nhóm thứ hai là {n2} × {m2_s} = {s2_s}. "
                f"Gộp lại được tổng chung {s1_s} + {s2_s} = {s_tot_s} trên {n_total} giá trị, "
                f"nên trung bình mẫu chung = {s_tot_s} / {n_total} = {ans_s}."
            ),
            "answer_frac": pooled,
            "distractors": [
                unweighted,
                (n2 * m1 + n1 * m2) / n_total,
                m1 + m2,
                pooled + Fraction(1),
                pooled - Fraction(1),
            ],
        }

    if reasoning_type == "comparison":
        size_pairs = [(4, 5), (3, 5), (4, 6), (3, 4), (5, 6)]
        n1, n2 = size_pairs[variant % len(size_pairs)]
        m2 = Fraction(11 + ((variant * 3) % 19))
        diff = Fraction(2 + (variant % 5)) + (Fraction(1, 2) if variant % 3 == 1 else Fraction(0))
        m1 = m2 + diff
        vals1_offsets = {
            3: (-2, 0, 2),
            4: (-3, -1, 1, 3),
            5: (-4, -2, 0, 2, 4),
        }[n1]
        vals2_offsets = {
            4: (-4, -2, 2, 4),
            5: (-6, -2, 0, 2, 6),
            6: (-5, -3, -1, 1, 3, 5),
        }[n2]
        vals1 = [m1 + Fraction(off) for off in vals1_offsets]
        vals2 = [m2 + Fraction(off) for off in vals2_offsets]
        if len(vals1) >= 4:
            vals1 = [vals1[1], vals1[3], vals1[0], vals1[2]] + vals1[4:]
        if len(vals2) >= 4:
            vals2 = [vals2[2], vals2[0], vals2[3], vals2[1]] + vals2[4:]
        s1 = sum(vals1)
        s2 = sum(vals2)
        vals1_str = ", ".join(_format_decimal(v) or "" for v in vals1)
        vals2_str = ", ".join(_format_decimal(v) or "" for v in vals2)
        s1_s = _format_decimal(s1)
        s2_s = _format_decimal(s2)
        m1_s = _format_decimal(m1)
        m2_s = _format_decimal(m2)
        ans_s = _format_decimal(diff)
        return {
            "reasoning_type": "comparison",
            "tokens": tuple((_format_decimal(v) or "") for v in vals1 + vals2),
            "question": (
                f"Xét hai tập dữ liệu: tập thứ nhất gồm {n1} giá trị ({vals1_str}) "
                f"và tập thứ hai gồm {n2} giá trị ({vals2_str}). "
                f"Trung bình mẫu của tập thứ nhất lớn hơn trung bình mẫu của tập thứ hai bao nhiêu đơn vị?"
            ),
            "explanation": (
                f"Trung bình mẫu tập thứ nhất là {s1_s} / {n1} = {m1_s}. "
                f"Trung bình mẫu tập thứ hai là {s2_s} / {n2} = {m2_s}. "
                f"Hiệu hai trung bình mẫu là {m1_s} - {m2_s} = {ans_s}."
            ),
            "answer_frac": diff,
            "distractors": [
                abs(s1 - s2),
                abs(s1 - s2) / (n1 + n2),
                (m1 + m2) / 2,
                diff + Fraction(1),
                diff + Fraction(2),
            ],
        }

    return None


def _parse_numeric_list(text: str) -> Optional[list[Fraction]]:
    parts = [p.strip() for p in str(text or "").split(",") if p.strip()]
    if not parts:
        return None
    nums: list[Fraction] = []
    for part in parts:
        val = _parse_number(part)
        if val is None:
            return None
        nums.append(val)
    return nums


def _eval_arithmetic_expr(expr: str) -> Optional[Fraction]:
    """Evaluate a simple rational arithmetic expression with +, -, −, *, ×, /, ÷ respecting precedence."""
    norm_expr = unicodedata.normalize("NFC", str(expr or "")).replace("\u2212", "-").replace("÷", "/")
    token_re = re.compile(r"\(\s*-\d+(?:\.\d+)?\s*\)|-?\d+(?:\.\d+)?|[+\-×*/]")
    raw_tokens = token_re.findall(norm_expr)
    if not raw_tokens or "".join(raw_tokens) != re.sub(r"\s+", "", norm_expr):
        return None
    values: list[Fraction] = []
    ops: list[str] = []
    expect_num = True
    for tok in raw_tokens:
        if expect_num:
            cleaned = tok.strip("() ")
            num = _parse_number(cleaned)
            if num is None:
                return None
            values.append(num)
            expect_num = False
        else:
            if tok not in {"+", "-", "×", "*", "/"}:
                return None
            ops.append(tok)
            expect_num = True
    if expect_num or len(values) != len(ops) + 1:
        return None

    # Pass 1: multiplication and division left-to-right
    v_stack = [values[0]]
    o_stack: list[str] = []
    for op, nxt in zip(ops, values[1:]):
        if op in {"×", "*"}:
            v_stack[-1] = v_stack[-1] * nxt
        elif op == "/":
            if nxt == 0:
                return None
            v_stack[-1] = v_stack[-1] / nxt
        else:
            o_stack.append(op)
            v_stack.append(nxt)

    # Pass 2: addition and subtraction left-to-right
    acc = v_stack[0]
    for op, nxt in zip(o_stack, v_stack[1:]):
        acc = acc + nxt if op == "+" else acc - nxt
    return acc


def _independent_solve_sample_mean_question(question_text: str) -> Optional[tuple[str, Fraction, dict[str, Any]]]:
    """Independently classify and solve any of the 5 sample-mean reasoning question formats."""
    q = " ".join(unicodedata.normalize("NFC", str(question_text or "")).split())
    num_tok = r"(-?\d+(?:[.,]\d+)?)"

    # 1. Direct
    m = re.search(
        r"gồm\s+(\d+)\s+giá\s+trị\s*:\s*(.+?)\.\s*Trung\s+bình\s+mẫu\b",
        q,
        re.IGNORECASE,
    )
    if m:
        n = int(m.group(1))
        vals = _parse_numeric_list(m.group(2))
        if vals and len(vals) == n and n >= 2:
            total = sum(vals)
            return "direct", total / n, {"n": n, "total": total, "result": total / n}

    # 2. Missing element
    m = re.search(
        rf"gồm\s+(\d+)\s+quan\s+sát\s+có\s+trung\s+bình\s+mẫu\s+(?:đúng\s+)?bằng\s+{num_tok}\.\s*"
        r"Biết\s+(\d+)\s+giá\s+trị\s+đầu\s+tiên\s+lần\s+lượt\s+là\s+(.+?)\.\s*Giá\s+trị\s+của\s+quan\s+sát\b",
        q,
        re.IGNORECASE,
    )
    if m:
        n = int(m.group(1))
        mean_val = _parse_number(m.group(2))
        k = int(m.group(3))
        known = _parse_numeric_list(m.group(4))
        if mean_val is not None and known and len(known) == k and k == n - 1 and n >= 3:
            total = mean_val * n
            missing = total - sum(known)
            return "missing_element", missing, {"n": n, "total": total, "known_sum": sum(known), "result": missing}

    # 3a. Sample update - add
    m = re.search(
        rf"ban\s+đầu\s+gồm\s+(\d+)\s+giá\s+trị\s+có\s+trung\s+bình\s+mẫu\s+là\s+{num_tok}\.\s*"
        rf"Khi\s+thêm\s+1\s+giá\s+trị\s+mới\s+bằng\s+{num_tok}\s+vào\s+mẫu.*?cả\s+(\d+)\s+giá\s+trị",
        q,
        re.IGNORECASE,
    )
    if m:
        n1 = int(m.group(1))
        m1 = _parse_number(m.group(2))
        x_new = _parse_number(m.group(3))
        n2 = int(m.group(4))
        if m1 is not None and x_new is not None and n2 == n1 + 1 and n1 >= 1:
            s1 = m1 * n1
            s2 = s1 + x_new
            return "sample_update", s2 / n2, {"s1": s1, "s2": s2, "n2": n2, "result": s2 / n2}

    # 3b. Sample update - replace
    m = re.search(
        rf"gồm\s+(\d+)\s+quan\s+sát\s+có\s+trung\s+bình\s+mẫu\s+là\s+{num_tok}\.\s*"
        rf"Nếu\s+thay\s+thế\s+một\s+quan\s+sát\s+có\s+giá\s+trị\s+{num_tok}\s+trong\s+mẫu\s+bằng\s+giá\s+trị\s+mới\s+{num_tok}",
        q,
        re.IGNORECASE,
    )
    if m:
        n = int(m.group(1))
        m1 = _parse_number(m.group(2))
        x_old = _parse_number(m.group(3))
        x_new = _parse_number(m.group(4))
        if m1 is not None and x_old is not None and x_new is not None and n >= 2:
            s1 = m1 * n
            s2 = s1 - x_old + x_new
            return "sample_update", s2 / n, {"s1": s1, "s2": s2, "n": n, "result": s2 / n}

    # 4. Group combine
    m = re.search(
        rf"Nhóm\s+thứ\s+nhất\s+gồm\s+(\d+)\s+giá\s+trị\s+có\s+trung\s+bình\s+mẫu\s+là\s+{num_tok};\s*"
        rf"nhóm\s+thứ\s+hai\s+gồm\s+(\d+)\s+giá\s+trị\s+có\s+trung\s+bình\s+mẫu\s+là\s+{num_tok}\.\s*"
        r"Khi\s+gộp\s+cả\s+hai\s+nhóm\s+thành\s+một\s+mẫu\s+gồm\s+(\d+)\s+giá\s+trị",
        q,
        re.IGNORECASE,
    )
    if m:
        n1 = int(m.group(1))
        m1 = _parse_number(m.group(2))
        n2 = int(m.group(3))
        m2 = _parse_number(m.group(4))
        n_tot = int(m.group(5))
        if m1 is not None and m2 is not None and n_tot == n1 + n2 and n1 >= 1 and n2 >= 1:
            s1 = n1 * m1
            s2 = n2 * m2
            s_tot = s1 + s2
            return "group_combine", s_tot / n_tot, {"s1": s1, "s2": s2, "s_tot": s_tot, "n_tot": n_tot, "result": s_tot / n_tot}

    # 5. Comparison
    m = re.search(
        r"tập\s+thứ\s+nhất\s+gồm\s+(\d+)\s+giá\s+trị\s*\(([^)]+)\)\s*và\s*"
        r"tập\s+thứ\s+hai\s+gồm\s+(\d+)\s+giá\s+trị\s*\(([^)]+)\)\.\s*"
        r"Trung\s+bình\s+mẫu\s+của\s+tập\s+thứ\s+nhất\s+lớn\s+hơn\s+trung\s+bình\s+mẫu\s+của\s+tập\s+thứ\s+hai",
        q,
        re.IGNORECASE,
    )
    if m:
        n1 = int(m.group(1))
        vals1 = _parse_numeric_list(m.group(2))
        n2 = int(m.group(3))
        vals2 = _parse_numeric_list(m.group(4))
        if vals1 and vals2 and len(vals1) == n1 and len(vals2) == n2 and n1 >= 1 and n2 >= 1:
            m1 = sum(vals1) / n1
            m2 = sum(vals2) / n2
            return "comparison", m1 - m2, {"s1": sum(vals1), "s2": sum(vals2), "m1": m1, "m2": m2, "result": m1 - m2}

    return None


def _explanation_matches_independent_solution(
    explanation: str,
    solved: tuple[str, Fraction, dict[str, Any]],
) -> tuple[bool, str]:
    """Independently verify full step arithmetic and final value stated in explanation."""
    if not isinstance(explanation, str) or len(explanation.strip()) < 20:
        return False, "missing_explanation"
    if re.search(r"\b(?:đáp\s+án|lựa\s+chọn|option|choice)\s+[A-D]\b", explanation, re.IGNORECASE):
        return False, "explanation_references_choice_letter"

    rtype, ans_frac, info = solved
    ans_str = _format_decimal(ans_frac, max_places=2)
    if not ans_str:
        return False, "non_terminating_answer"

    norm_exp = (
        " ".join(unicodedata.normalize("NFC", explanation).split())
        .replace("\u2212", "-")
        .replace("÷", "/")
    )
    # Verify complete `expr = rhs` arithmetic equalities claimed in explanation.
    eq_pattern = re.compile(
        r"(?<![.\d\w])((?:\(-?\d+(?:\.\d+)?\)|-?\d+(?:\.\d+)?)(?:\s*[+\-×*/]\s*(?:\(-?\d+(?:\.\d+)?\)|-?\d+(?:\.\d+)?))+)\s*=\s*(-?\d+(?:\.\d+)?)(?![.\d])"
    )
    for lhs_expr, rhs_s in eq_pattern.findall(norm_exp):
        lhs_val = _eval_arithmetic_expr(lhs_expr)
        rhs_val = _parse_number(rhs_s)
        if lhs_val is None or rhs_val is None:
            return False, "unparseable_arithmetic_step"
        if lhs_val != rhs_val:
            return False, "explanation_arithmetic_mismatch"

    # Extract trailing numeric conclusion (`= <final>` near end of explanation)
    eq_results = re.findall(r"=\s*(-?\d+(?:\.\d+)?)", norm_exp)
    if not eq_results:
        return False, "explanation_missing_computed_result"
    final_num = _parse_number(eq_results[-1])
    if final_num != ans_frac:
        return False, "explanation_final_value_mismatch"

    required_vals: list[Fraction] = [info["result"]]
    if rtype == "direct":
        required_vals.append(info["total"])
    elif rtype == "missing_element":
        required_vals.extend([info["total"], info["known_sum"]])
    elif rtype == "sample_update":
        required_vals.extend([info["s1"], info["s2"]])
    elif rtype == "group_combine":
        required_vals.extend([info["s1"], info["s2"], info["s_tot"]])
    elif rtype == "comparison":
        required_vals.extend([info["m1"], info["m2"]])

    parsed_numbers = {
        _parse_number(tok)
        for tok in re.findall(r"-?\d+(?:\.\d+)?", norm_exp)
    }
    if any(val not in parsed_numbers for val in required_vals):
        return False, "explanation_missing_intermediate_result"

    return True, "ok"


def is_sample_mean_question(question: dict[str, Any]) -> bool:
    """Return True when a candidate question is structured as a sample-mean reasoning problem."""
    if not isinstance(question, dict):
        return False
    return _independent_solve_sample_mean_question(str(question.get("question") or "")) is not None


def verify_sample_mean_question(
    question: dict[str, Any],
    chunk_text: str,
    *,
    context_passages: Optional[list[dict[str, Any]]] = None,
    searcher: Any = None,
    document_lookup: Any = None,
) -> tuple[bool, str]:
    """Independently verify source binding, arithmetic uniqueness, and explanation fidelity."""
    if not isinstance(question, dict):
        return False, "invalid_question"
    source_info = question.get("source") if isinstance(question.get("source"), dict) else {}
    ev_quote_raw = question.get("evidence_quote")
    snippet_raw = source_info.get("snippet")
    quote = str(ev_quote_raw or snippet_raw or "").strip()
    if len(quote) < 20:
        return False, "missing_evidence_quote"

    top_cid = question.get("source_chunk_id")
    src_cid = source_info.get("chunk_id")
    if top_cid is not None and src_cid is not None and str(top_cid) != str(src_cid):
        return False, "chunk_location_mismatch"
    top_page = question.get("page_num")
    src_page = source_info.get("page_num")
    if top_page is not None and src_page is not None:
        try:
            if int(top_page) != int(src_page):
                return False, "chunk_location_mismatch"
        except (TypeError, ValueError):
            return False, "chunk_location_mismatch"

    top_doc = question.get("doc_id")
    src_doc = source_info.get("doc_id")
    if top_doc is not None and src_doc is not None:
        try:
            if int(top_doc) != int(src_doc):
                return False, "chunk_location_mismatch"
        except (TypeError, ValueError):
            return False, "chunk_location_mismatch"

    top_mat = str(question.get("material_id") or "").strip() or None
    src_mat = str(source_info.get("material_id") or "").strip() or None
    if top_mat is not None and src_mat is not None and top_mat != src_mat:
        return False, "chunk_location_mismatch"
    eff_mat = src_mat if src_mat is not None else top_mat
    eff_priv = bool(
        question.get("is_private")
        or source_info.get("is_private")
        or eff_mat is not None
    )
    eff_doc = src_doc if src_doc is not None else top_doc
    if eff_priv and eff_doc is not None:
        return False, "chunk_location_mismatch"

    passage_obj: dict[str, Any] = {
        "chunk_id": src_cid if src_cid is not None else (top_cid if top_cid is not None else 1),
        "doc_id": eff_doc,
        "material_id": eff_mat,
        "is_private": eff_priv,
        "page_num": top_page if top_page is not None else (src_page if src_page is not None else 1),
        "filename": source_info.get("filename") or "",
        "text": chunk_text,
        "safe_text": chunk_text,
    }
    # If full passage metadata is available in context_passages for same chunk_id, reuse it so
    # private/source/page boundaries, page_quality, filename, and DB binding checks apply faithfully.
    matching_cands = [
        cand
        for cand in (context_passages or ())
        if isinstance(cand, dict) and str(cand.get("chunk_id")) == str(passage_obj["chunk_id"])
    ]
    if matching_cands:
        explicit_boundary = (
            eff_doc is not None
            or eff_mat is not None
            or ("is_private" in source_info)
            or ("is_private" in question)
        )
        if explicit_boundary and len(matching_cands) > 1:
            filtered_cands = [
                cand
                for cand in matching_cands
                if _passage_is_private(cand) == eff_priv
                and (not eff_priv or _passage_material_id(cand) == eff_mat)
                and (eff_doc is None or _passage_doc_id(cand) == int(eff_doc))
            ]
            if len(filtered_cands) != 1:
                return False, "chunk_location_mismatch"
            cand = filtered_cands[0]
        elif len(matching_cands) > 1:
            first = matching_cands[0]
            if any(not _same_source_page_scope(first, other) for other in matching_cands[1:]):
                return False, "chunk_location_mismatch"
            cand = first
        else:
            cand = matching_cands[0]

        cand_priv = _passage_is_private(cand)
        cand_mat = _passage_material_id(cand)
        cand_doc = _passage_doc_id(cand)
        if cand_doc == -1:
            return False, "chunk_location_mismatch"
        if eff_priv != cand_priv:
            if eff_priv or ("is_private" in source_info) or ("is_private" in question) or (eff_doc is not None):
                return False, "chunk_location_mismatch"
        if eff_mat is not None and cand_mat != eff_mat:
            return False, "chunk_location_mismatch"
        if eff_doc is not None:
            try:
                if cand_doc is None or int(eff_doc) != cand_doc:
                    return False, "chunk_location_mismatch"
            except (TypeError, ValueError):
                return False, "chunk_location_mismatch"
        src_filename = unicodedata.normalize("NFC", str(source_info.get("filename") or "").strip())
        cand_filename = unicodedata.normalize("NFC", str(cand.get("filename") or "").strip())
        if src_filename and cand_filename and src_filename != cand_filename:
            return False, "chunk_location_mismatch"
        if cand.get("page_num") is not None:
            for explicit_page in (top_page, src_page):
                if explicit_page is None:
                    continue
                try:
                    if int(explicit_page) != int(cand["page_num"]):
                        return False, "chunk_location_mismatch"
                except (TypeError, ValueError):
                    return False, "chunk_location_mismatch"
        if isinstance(chunk_text, str) and chunk_text.strip():
            cand_variants = {
                _norm_ws(strip_source_review_banner(str(v)))
                for v in (
                    cand.get("text"),
                    cand.get("safe_text"),
                    sanitize_for_prompt_context(str(cand.get("text") or "")) if cand.get("text") else "",
                )
                if isinstance(v, str) and v.strip()
            }
            if cand_variants and _norm_ws(strip_source_review_banner(chunk_text)) not in cand_variants:
                return False, "chunk_text_version_mismatch"
        passage_obj = cand

    extracted = _extract_sample_mean_rule_candidates(
        passage_obj,
        context_passages=context_passages,
        searcher=searcher,
        document_lookup=document_lookup,
    )
    if extracted is None:
        return False, "unbound_or_disqualified_mean_source"
    matched_quotes, binding, active_source_text = extracted
    if ("..." in quote or "\u2026" in quote) and (
        "..." not in active_source_text and "\u2026" not in active_source_text
    ):
        return False, "quote_contains_ungrounded_ellipsis"
    if _UNRESOLVED_SOURCE_RE.search(quote) or _span_has_hazard(quote):
        return False, "quote_has_hazard"

    from backend.practice import PracticeService

    active_page = int(binding.get("page_num", passage_obj.get("page_num", 1)) or 1)
    cleaned_quote = _normalize_pdf_column_text(quote, page_num=active_page)

    in_source = (
        _chunk_contains_normalized_span(passage_obj, quote, page_num=active_page)
        or (
            bool(cleaned_quote)
            and _chunk_contains_normalized_span(passage_obj, cleaned_quote, page_num=active_page)
        )
    )
    if not in_source:
        return False, "quote_not_bound_to_verified_rule"

    cleaned_no_trail = (cleaned_quote or quote).strip().rstrip(".!?:; ")
    matched_norm_set = {_norm_ws(mq.rstrip(".!?:; ")) for mq in matched_quotes}
    matched_rule = _norm_ws(cleaned_no_trail) in matched_norm_set
    if not matched_rule:
        # Stripped citation snippet inside a verified rule span (e.g., stripped dictionary sense tag
        # or trailing cross-reference), still carrying the arithmetic mean rule or operation.
        has_rule_core = _has_mean_formula_components(cleaned_quote or quote) or (
            _has_mean_operation_only(cleaned_quote or quote)
            and not _NON_ARITHMETIC_MEAN_RE.search(cleaned_quote or quote)
        )
        is_stripped_subquote = has_rule_core and any(
            PracticeService.extract_supporting_evidence(mq, quote)
            or (cleaned_no_trail and PracticeService.extract_supporting_evidence(mq, cleaned_no_trail))
            for mq in matched_quotes
        )
        # Wider enclosing clean window on the verified source/page containing a verified rule span.
        is_clean_enclosing_window = (
            len(quote) <= 800
            and _has_mean_formula_components(cleaned_quote or quote)
            and not any(
                _span_has_hazard(s)
                or (_MEAN_CONTEXT_REF_RE.search(_NON_ARITHMETIC_MEAN_RE.sub(" ", s)) and _sentence_hazard(s))
                for _, _, s in _split_sentences(cleaned_quote or quote)
            )
            and any(
                PracticeService.extract_supporting_evidence(quote, mq)
                or (cleaned_quote and PracticeService.extract_supporting_evidence(cleaned_quote, mq))
                for mq in matched_quotes
            )
        )
        if not (is_stripped_subquote or is_clean_enclosing_window):
            return False, "quote_not_bound_to_verified_rule"

    solved = _independent_solve_sample_mean_question(str(question.get("question") or ""))
    if solved is None:
        return False, "unrecognized_sample_mean_problem"
    _, expected_frac, _ = solved

    raw_choices = question.get("choices")
    if isinstance(raw_choices, dict):
        choices_map = {str(k).strip().upper(): str(v).strip() for k, v in raw_choices.items()}
        choice_items = [{"label": lbl, "text": txt} for lbl, txt in choices_map.items()]
    elif isinstance(raw_choices, list):
        choices_map = {
            str(it.get("label", "")).strip().upper(): str(it.get("text", "")).strip()
            for it in raw_choices
            if isinstance(it, dict)
        }
        choice_items = list(raw_choices)
    else:
        return False, "invalid_choices_container"

    if set(choices_map) != {"A", "B", "C", "D"} or len(choice_items) != 4:
        return False, "choices_must_have_abcd"
    if len({_norm_ws(choices_map[k]) for k in ("A", "B", "C", "D")}) != 4:
        return False, "duplicate_choice_text"
    if equivalent_choice_pair(choice_items) is not None or potential_choice_collision(choice_items):
        return False, "choice_collision"

    parsed_choices: dict[str, Fraction] = {}
    for label in ("A", "B", "C", "D"):
        parsed = _parse_number(choices_map[label])
        if parsed is None:
            return False, "non_numeric_choice"
        parsed_choices[label] = parsed
    if len(set(parsed_choices.values())) != 4:
        return False, "duplicate_numeric_choice"
    matching_labels = [lbl for lbl, val in parsed_choices.items() if val == expected_frac]
    if len(matching_labels) != 1:
        return False, "non_unique_answer"

    declared = str(question.get("answer") or "").strip().upper()
    if declared != matching_labels[0]:
        return False, "answer_key_mismatch"

    expl_ok, expl_reason = _explanation_matches_independent_solution(
        str(question.get("explanation") or ""),
        solved,
    )
    if not expl_ok:
        return False, expl_reason
    return True, "ok"


def _preferred_reasoning_order(
    exclude_questions: Optional[list[str]],
    base_seed: int,
    *,
    historical_exclude_questions: Optional[list[str]] = None,
) -> list[str]:
    counts = {rtype: 0 for rtype in MEAN_REASONING_TYPES}
    for q in exclude_questions or ():
        solved = _independent_solve_sample_mean_question(str(q or ""))
        if solved is not None and solved[0] in counts:
            counts[solved[0]] += 1
    hist_counts = {rtype: 0 for rtype in MEAN_REASONING_TYPES}
    for q in historical_exclude_questions or ():
        solved = _independent_solve_sample_mean_question(str(q or ""))
        if solved is not None and solved[0] in hist_counts:
            hist_counts[solved[0]] += 1
    rot = base_seed % len(MEAN_REASONING_TYPES)
    rotated_index = {
        MEAN_REASONING_TYPES[(i + rot) % len(MEAN_REASONING_TYPES)]: i
        for i in range(len(MEAN_REASONING_TYPES))
    }
    return sorted(
        MEAN_REASONING_TYPES,
        key=lambda rt: (counts[rt], hist_counts[rt], rotated_index[rt]),
    )


def source_sample_mean_proposals(
    passages: list[dict[str, Any]],
    count: int,
    *,
    exclude_questions: Optional[list[str]] = None,
    historical_exclude_questions: Optional[list[str]] = None,
    exclude_answers: Optional[set[str]] = None,
    topic: Optional[str] = None,
    explicit_topic: Optional[str] = None,
    context_passages: Optional[list[dict[str, Any]]] = None,
    searcher: Any = None,
    document_lookup: Any = None,
) -> Optional[list[dict[str, Any]]]:
    """Propose up to `count` diverse, independently verified sample-mean medium exercises."""
    if count < 1 or not passages:
        return None
    if not topic_allows_sample_mean(topic, passages, explicit_topic=explicit_topic):
        return None

    scope_context = context_passages if context_passages is not None else passages
    verified_chunks: list[tuple[dict[str, Any], str, dict[str, Any], set[tuple[str, ...]]]] = []
    for pas in passages:
        if not isinstance(pas, dict):
            continue
        extracted = _extract_sample_mean_rule_candidates(
            pas,
            context_passages=scope_context,
            searcher=searcher,
            document_lookup=document_lookup,
        )
        if extracted is None:
            continue
        quotes, binding, active_source_text = extracted
        cleaned_source_text = _normalize_pdf_column_text(
            active_source_text or str(pas.get("safe_text") or pas.get("text") or ""),
            page_num=binding.get("page_num"),
        )
        verified_chunks.append((pas, quotes[0], binding, _source_number_tuples(cleaned_source_text)))

    if not verified_chunks:
        return None

    excluded_q_norms = {
        _norm_ws(q)
        for q in tuple(exclude_questions or ()) + tuple(historical_exclude_questions or ())
        if isinstance(q, str) and q.strip()
    }
    used_answers = {_norm_ws(a) for a in (exclude_answers or set()) if isinstance(a, str) and a.strip()}
    proposals: list[dict[str, Any]] = []
    letter_counts = {slot: 0 for slot in range(4)}

    seed_digest = hashlib.sha256(
        "\0".join(
            f"{b['chunk_id']}:{b['chunk_sha256']}" for _, _, b, _ in verified_chunks
        ).encode("utf-8")
    ).digest()
    base_seed = seed_digest[0]
    base_order = _preferred_reasoning_order(
        exclude_questions,
        base_seed,
        historical_exclude_questions=historical_exclude_questions,
    )
    variant_cursor = {rtype: 0 for rtype in MEAN_REASONING_TYPES}

    slot_idx = 0
    max_rounds = count * 30
    rounds = 0
    while len(proposals) < count and rounds < max_rounds:
        rtype = base_order[slot_idx % len(base_order)]
        chunk_entry = verified_chunks[slot_idx % len(verified_chunks)]
        pas, quote, binding, source_tuples = chunk_entry
        chunk_id = binding["chunk_id"]
        raw_chunk_text = str(pas.get("safe_text") or pas.get("text") or "")

        emitted_for_slot = False
        for _attempt in range(40):
            rounds += 1
            var = variant_cursor[rtype]
            variant_cursor[rtype] += 1
            scen = _scenario_for_type(rtype, var + (base_seed % 7))
            if scen is None:
                continue
            q_norm = _norm_ws(scen["question"])
            if q_norm in excluded_q_norms:
                continue
            tok_tuple = scen.get("tokens") or ()
            if len(tok_tuple) >= 3 and any(tok_tuple[i:i + k] in source_tuples for k in (3, 4, 5) for i in range(0, max(0, len(tok_tuple) - k + 1))):
                continue
            ans_str = _format_decimal(scen["answer_frac"], max_places=2)
            if not ans_str or _norm_ws(ans_str) in used_answers:
                continue

            item_seed = hashlib.sha256(f"{quote}\0{rtype}\0{var}".encode("utf-8")).digest()
            preferred_slot = min(range(4), key=lambda s: (letter_counts[s], (s - (item_seed[0] % 4)) % 4))
            built_choices = _build_unique_choices(
                scen["answer_frac"],
                scen["distractors"],
                item_seed,
                preferred_slot=preferred_slot,
            )
            if built_choices is None:
                continue
            choices_dict, answer_letter, _ = built_choices

            candidate = {
                "source_chunk_id": chunk_id,
                "page_num": binding["page_num"],
                "evidence_quote": quote,
                "question": scen["question"],
                "choices": choices_dict,
                "answer": answer_letter,
                "explanation": scen["explanation"],
            }
            candidate_for_verify = {
                **candidate,
                "source": {
                    "doc_id": binding.get("doc_id"),
                    **({"material_id": binding.get("material_id")} if binding.get("material_id") else {}),
                    **({"is_private": True} if binding.get("is_private") else {}),
                    "chunk_id": chunk_id,
                    "page_num": binding["page_num"],
                    "filename": pas.get("filename") or "",
                    "snippet": quote,
                },
            }
            ok, _ = verify_sample_mean_question(
                candidate_for_verify,
                raw_chunk_text,
                context_passages=scope_context,
                searcher=searcher,
                document_lookup=document_lookup,
            )
            if not ok:
                continue

            proposals.append(candidate)
            excluded_q_norms.add(q_norm)
            used_answers.add(_norm_ws(ans_str))
            letter_counts["ABCD".index(answer_letter)] += 1
            emitted_for_slot = True
            break

        slot_idx += 1
        if not emitted_for_slot and slot_idx >= len(base_order) * 2 and not proposals:
            break

    return proposals if proposals else None
