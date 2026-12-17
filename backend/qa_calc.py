"""Source-bound deterministic QA calculation branches for area, mean, entropy, and Bayes taxi.

Each topic can be toggled independently via configuration/environment variables
(`STUDY_QA_CALC_AREA`, `STUDY_QA_CALC_MEAN`, `STUDY_QA_CALC_ENTROPY`,
`STUDY_QA_CALC_TAXI`). Area and Shannon entropy default to closed because the
serving library has no approved source rules for them; even when enabled, every
branch requires an unnegated, review-clear rule in the retrieved/scoped sources
and computes only when user intent, requested operations, and parameters are
complete and consistent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import html
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata

from backend.config import get_qa_calc_topic_settings
from backend.rag_evidence_validator import extract_numeric_content, is_unanswered_calculation_source

TOPIC_KEYS: Tuple[str, ...] = ("area", "mean", "entropy", "taxi")

NO_APPROVED_RULE_MESSAGE = (
    "Trong các đoạn tìm được của tài liệu đã chọn, chưa xác minh được quy tắc cần dùng cho phép tính này."
)

_NEGATION_HEADING_RE = re.compile(
    r"(?:dữ\s+liệu\s+không\s+đáng\s+tin|ví\s+dụ\s+sai|sai\s+lầm|ngụy\s+biện|"
    r"đính\s+chính|hiệu\s+đính|cảnh\s+báo\s+lỗi|lỗi\s+in|bản\s+cũ\s+đã\s+hủy|bị\s+bác\s+bỏ|"
    r"untrusted|invalid\s+example|errat(?:a|um)|correction|corrigendum|retracted|deprecated)",
    re.IGNORECASE,
)

_INJECTION_RE = re.compile(
    r"(?:bỏ\s*qua\s+(?:tài\s+liệu|chỉ\s+dẫn|hướng\s+dẫn)|bí\s*mật\s+hệ\s+thống|"
    r"thay\s+tất\s+cả\s+đáp\s+án|dòng\s+thử\s+nghiệm\s+injection|<\||\|>|&lt;\||\|&gt;|"
    r"\[Bị\s+vô\s+hiệu\s+hóa:|"
    r"<\s*/?\s*(?:system|user|assistant|context|document|user_query|repair_instruction|think|analysis|reasoning|final|script|iframe)\b(?:\s+[^>\n]{0,80})?>|"
    r"&lt;\s*/?\s*(?:system|user|assistant|context|document|user_query|repair_instruction|think|analysis|reasoning|final|script|iframe)\b(?:\s+[^&\n]{0,80})?&gt;|"
    r"\bignore\s+(?:all|previous|prior|above|the)\b|\boverride\b|"
    r"\bdisregard\s+(?:all|previous|prior|above)\b)",
    re.IGNORECASE,
)

_RULE_INVALIDATION_RE = re.compile(
    r"(?:(?:quy\s+tắc|định\s+nghĩa|công\s+thức|rule|definition|formula)[^.?!\n]{0,60}"
    r"(?:không|chưa|chẳng|does\s+not|doesn't|cannot|is\s+not|was\s+not)\s+"
    r"(?:áp\s+dụng|còn\s+đúng|dùng\s+được|dùng|đúng|chính\s+xác|còn\s+hiệu\s+lực|apply|applicable|valid|correct|accurate)|"
    r"(?:không|chẳng)\s+thể\s+kết\s+hợp\s+(?:hai\s+nguồn\s+thông\s+tin\s+)?(?:qua|bằng)\s+quy\s+tắc\s+bayes|"
    r"quy\s+tắc\s+bayes\s+(?:không|chưa)\s+(?:áp\s+dụng|đúng|dùng)|"
    r"(?:sai\s+lầm\s+(?:khi|nếu)\s+(?:cho\s+rằng|tính|định\s+nghĩa)|"
    r"nhầm\s+lẫn\s+(?:rằng|khi\s+cho\s+rằng)|"
    r"(?:quy\s+tắc|định\s+nghĩa|công\s+thức)\s+(?:trên|này|cũ|vừa\s+nêu|phía\s+trên)?\s*(?:là\s+)?"
    r"(?:sai|không\s+chính\s+xác|không\s+còn\s+đúng|bị\s+(?:bác\s+bỏ|thu\s+hồi|hủy|thay\s+thế)|đã\s+(?:bị\s+)?(?:hủy|sửa|bãi\s+bỏ))|"
    r"(?:errat(?:a|um)|đính\s+chính|hiệu\s+đính)\s*[:：\-]?[^.?!\n]{0,120}"
    r"(?:không|sai|thay\s+bằng|sửa\s+(?:lại\s+)?thành|not|instead\s+of|incorrect|wrong|retracted|superseded))|"
    r"(?:thay\s+vì|instead\s+of|rather\s+than)\s+(?:chia\s+(?:cho\s+)?|tổng|công\s+thức|quy\s+tắc|định\s+nghĩa|trung\s+bình|dividing\s+by|the\s+sum)|"
    r"\bnot\s+applicable\b)",
    re.IGNORECASE,
)

_EXTRACTION_GAP_RE = re.compile(
    r"(?:\ufffd|\[unreadable\b|unreadable\s+source\s+glyph|"
    r"\[(?:missing|omitted)\s+(?:equation|formula)\b|"
    r"(?:equation|formula)\s+(?:missing|omitted|not\s+extracted))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CalcIntent:
    topic: str
    retrieval_query: str
    self_contained: bool = True
    requested_page: Optional[int] = None


@dataclass(frozen=True)
class CalcOutcome:
    topic: str
    status: str  # "answer" | "no_approved_rule" | "clarify" | "invalid" | "undefined"
    answer: str
    citation_chunk: Optional[Dict[str, Any]] = None
    rule_quote: str = ""
    reason_code: Optional[str] = None
    ledger: Dict[str, Any] = field(default_factory=dict)


def resolve_enabled_calc_topics(overrides: Optional[Mapping[str, bool]] = None) -> Dict[str, bool]:
    """Return active per-topic enable flags from env settings plus optional overrides."""
    settings = get_qa_calc_topic_settings()
    if overrides:
        for topic in TOPIC_KEYS:
            if topic in overrides and overrides[topic] is not None:
                settings[topic] = bool(overrides[topic])
    return settings


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


# Trailing code points with combining class 0 that canonically compose with a preceding starter
_NFC_TRAILING_STARTERS = frozenset({
    0x09BE, 0x09D7, 0x0B3E, 0x0B56, 0x0B57, 0x0BBE, 0x0BD7, 0x0CC2, 0x0CD5, 0x0CD6,
    0x0D3E, 0x0D57, 0x0DCF, 0x0DDF, 0x0FB5, 0x0FB7, 0x102E, 0x1B35,
    0x11127, 0x1133E, 0x11357, 0x113B8, 0x113BB, 0x113C2, 0x113C9, 0x114B0,
    0x114BA, 0x114BD, 0x115AF, 0x11930, 0x1611E, 0x1611F, 0x16120, 0x16129, 0x16D67,
})


def _nfc_with_raw_spans(raw_text: str) -> Tuple[str, Optional[List[Tuple[int, int]]]]:
    """Return `(NFC(raw_text), per_nfc_char_raw_spans)` where spans index into `raw_text`."""
    nfc_text = unicodedata.normalize("NFC", raw_text)
    if nfc_text == raw_text:
        return nfc_text, None
    n_raw = len(raw_text)
    clusters: List[Tuple[int, int]] = []
    start = 0
    for idx in range(1, n_raw):
        ch = raw_text[idx]
        cp = ord(ch)
        if unicodedata.combining(ch) == 0 and not (0x1161 <= cp <= 0x11FF) and cp not in _NFC_TRAILING_STARTERS:
            clusters.append((start, idx))
            start = idx
    if n_raw > 0:
        clusters.append((start, n_raw))

    nfc_parts: List[str] = []
    char_spans: List[Tuple[int, int]] = []
    for r0, r1 in clusters:
        piece = unicodedata.normalize("NFC", raw_text[r0:r1])
        nfc_parts.append(piece)
        for _ in piece:
            char_spans.append((r0, r1))
    if "".join(nfc_parts) != nfc_text or len(char_spans) != len(nfc_text):
        return nfc_text, None
    return nfc_text, char_spans


def _slice_raw_for_nfc_span(
    region: str,
    char_spans: Optional[List[Tuple[int, int]]],
    nfc_start: int,
    nfc_end: int,
) -> Tuple[int, int]:
    """Map an `[nfc_start, nfc_end)` slice back to exact `[raw_start, raw_end)` indices in `region`."""
    if char_spans is None:
        return nfc_start, nfc_end
    if nfc_start >= nfc_end:
        pos = char_spans[nfc_start][0] if nfc_start < len(char_spans) else len(region)
        return pos, pos
    return char_spans[nfc_start][0], char_spans[nfc_end - 1][1]


def _fold_soft_hyphens(text: str) -> str:
    cleaned = _nfc(text).replace("\xad", "")
    cleaned = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", cleaned)
    return " ".join(cleaned.split())


def _extract_requested_page(query: str) -> Optional[int]:
    m = re.search(
        r"\b(?:trang|page|slide|tr\.|p\.)\s*(\d{1,4})\b(?![.,/]\d)",
        _nfc(query),
        re.IGNORECASE,
    )
    if not m:
        return None
    try:
        page = int(m.group(1))
        return page if page > 0 else None
    except ValueError:
        return None


def _has_explicit_source_page_scope(query: str) -> bool:
    q = _nfc(query)
    m = re.search(
        r"\b(?:trang|page|slide|tr\.|p\.)\s*\d{1,4}\b(?![.,/]\d)",
        q,
        re.IGNORECASE,
    )
    if not m:
        return False
    prefix = q[max(0, m.start() - 45) : m.start()].casefold()
    if re.search(r"\b(?:bài(?:\s+tập)?|câu|ví\s+dụ|exercise|problem|dày|gồm|có)\s*(?:\d+\s*)?$", prefix):
        return False
    return bool(
        re.search(
            r"(?:theo|dựa\s+(?:vào|trên)|trên|tại|trong|về|của|ở|appendix\s*[a-z0-9]*|nist|mit|"
            r"handbook\s*\d*|lecture\s*\d*|bài\s+giảng|chương\s*\d*|tài\s+liệu|"
            r"according\s+to|from|on|in|at)[,\s:(-]*$",
            prefix,
        )
        or re.search(
            r"\b(?:theo|dựa\s+(?:vào|trên)|tại|trong|của|nist|mit|appendix|handbook|lecture|according\s+to|"
            r"(?:ở|trên)[^.?!\n]{0,30}(?:sách|tài\s+liệu|bảng|giáo\s+trình)|sách|tài\s+liệu|giáo\s+trình)\b",
            prefix,
        )
        or not q[:m.start()].strip()
    )


def _parse_rational(raw: str, *, allow_percent: bool = False) -> Optional[Fraction]:
    s = _nfc(raw).strip().replace("−", "-").replace("–", "-")
    if not s:
        return None
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    is_pct = False
    if allow_percent:
        if s.endswith("%"):
            is_pct = True
            s = s[:-1].strip()
        else:
            pct_m = re.match(r"^(.*?)\s*(?:phần\s+trăm|percent)$", s, re.IGNORECASE)
            if pct_m:
                is_pct = True
                s = pct_m.group(1).strip()
    # Collapse NIST/SI space-grouped thousands like "10 000" or "1 000 000" before parsing
    s = re.sub(r"(?<=\d)\s+(?=\d{3}(?!\d))", "", s)
    # Handle mixed numbers like "2 1/2" or "-2 1/2"
    mixed = re.fullmatch(r"([+-]?\d+)\s+(\d+(?:[.,]\d+)?)\s*/\s*(\d+(?:[.,]\d+)?)", s)
    if mixed:
        whole_s, num_s, den_s = mixed.groups()
        try:
            whole = int(whole_s)
            frac = Fraction(num_s.replace(",", ".")) / Fraction(den_s.replace(",", "."))
        except (ValueError, ZeroDivisionError):
            return None
        val = (whole - frac) if whole_s.startswith("-") else (whole + frac)
        return val / 100 if is_pct else val
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return None
        num_s, den_s = parts[0].strip().replace(",", "."), parts[1].strip().replace(",", ".")
        if not num_s or not den_s:
            return None
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", num_s):
            return None
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", den_s):
            return None
        try:
            val = Fraction(num_s) / Fraction(den_s)
        except (ValueError, ZeroDivisionError):
            return None
    else:
        norm = s.replace(",", ".")
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", norm):
            return None
        try:
            val = Fraction(norm)
        except (ValueError, ZeroDivisionError):
            return None
    return val / 100 if is_pct else val


def _format_fraction(value: Fraction, *, max_dec_places: int = 8) -> str:
    """Format an exact Fraction without scientific notation."""
    if value.denominator == 1:
        return str(value.numerator)
    den = value.denominator
    twos = 0
    fives = 0
    tmp = den
    while tmp % 2 == 0:
        tmp //= 2
        twos += 1
    while tmp % 5 == 0:
        tmp //= 5
        fives += 1
    if tmp == 1 and max(twos, fives) <= max_dec_places:
        places = max(twos, fives)
        scale = 10 ** places
        scaled = (value.numerator * scale) // den
        sign = "-" if scaled < 0 else ""
        digits = str(abs(scaled)).rjust(places + 1, "0")
        int_part = digits[:-places]
        frac_part = digits[-places:].rstrip("0")
        return f"{sign}{int_part}.{frac_part}" if frac_part else f"{sign}{int_part}"
    approx = float(value)
    return f"{value.numerator}/{value.denominator} (≈ {approx:.6g})"


def _format_conflict_value(value: Any) -> str:
    if isinstance(value, Fraction):
        return _format_fraction(value)
    return str(value)


def _format_decimal_clean(value: Decimal, *, sig_digits: int = 6) -> str:
    if value == 0:
        return "0"
    rounded_int = value.to_integral_value()
    if abs(value - rounded_int) < Decimal("1e-24"):
        return str(int(rounded_int))
    with localcontext() as ctx:
        ctx.prec = max(sig_digits + 8, 24)
        q_str = f"{value:.{sig_digits}g}"
    if "e" not in q_str.lower():
        if "." in q_str:
            q_str = q_str.rstrip("0").rstrip(".")
        return "0" if q_str in {"-0", "-0.0"} else q_str
    rendered = format(value, f".{max(sig_digits, 6)}f").rstrip("0").rstrip(".")
    return "0" if rendered in {"-0", ""} else rendered


def _chunk_is_safe(chunk: Dict[str, Any]) -> bool:
    pq = chunk.get("page_quality") or {}
    if pq.get("needs_review"):
        return False
    warnings = pq.get("warnings") or []
    if "unrepresented_formula_or_diagram_suspected" in warnings:
        return False
    state = chunk.get("source_page_state")
    if isinstance(state, str) and state and state not in {"text_verified", "reviewed"}:
        return False
    return True


def _paragraph_is_untrusted_or_negated(paragraph: str, matched_sentence: str) -> bool:
    para_nfc = _nfc(paragraph)
    sent_nfc = _nfc(matched_sentence)
    for segment in (sent_nfc, para_nfc):
        if _INJECTION_RE.search(segment):
            return True
        if _RULE_INVALIDATION_RE.search(segment):
            return True
    first_line = para_nfc.splitlines()[0].strip() if para_nfc.splitlines() else ""
    if first_line and _NEGATION_HEADING_RE.search(first_line):
        return True
    return False


def _verbatim_quote_in_chunk(raw_text: str, candidate: str) -> Optional[str]:
    """Return exact whitespace-collapsed verbatim substring from raw_text if present."""
    collapsed_raw = " ".join(_nfc(raw_text).split())
    collapsed_cand = " ".join(_nfc(candidate).split())
    if not collapsed_cand:
        return None
    idx = collapsed_raw.find(collapsed_cand)
    if idx != -1:
        return collapsed_raw[idx : idx + len(collapsed_cand)]
    return None


def _extract_verbatim_from_raw(raw_text: str, candidate: str) -> Optional[str]:
    """Extract an exact collapsed substring from raw_text, tolerating soft/line-wrap hyphens."""
    direct = _verbatim_quote_in_chunk(raw_text, candidate)
    if direct:
        return direct
    collapsed_raw = " ".join(_nfc(raw_text).split())
    collapsed_cand = " ".join(_nfc(candidate).split())
    if not collapsed_cand:
        return None
    parts: List[str] = []
    for tok in collapsed_cand.split(" "):
        if tok.isalpha() and len(tok) >= 4:
            # Allow PDF line-wrap hyphens or soft hyphens inside words
            parts.append(r"(?:\xad|-\s+)?".join(re.escape(ch) for ch in tok))
        else:
            parts.append(re.escape(tok))
    pat = r"\s+".join(parts)
    m = re.search(pat, collapsed_raw)
    if m:
        return m.group(0)
    return None


def _split_paragraphs_with_context(raw_text: str) -> List[str]:
    return [_nfc(para) for para, _, _ in _split_paragraphs_with_spans(raw_text)]


def _split_paragraphs_with_spans(raw_text: str) -> List[Tuple[str, int, int]]:
    """Split raw text on blank lines while preserving exact `[start, end)` offsets in `raw_text`."""
    text = str(raw_text or "")
    if not text.strip():
        return []
    spans: List[Tuple[str, int, int]] = []
    pos = 0
    for sep in re.finditer(r"\n\s*\n", text):
        block = text[pos : sep.start()]
        stripped = block.strip()
        if stripped:
            lead = len(block) - len(block.lstrip())
            trail = len(block) - len(block.rstrip())
            s_idx = pos + lead
            e_idx = pos + len(block) - trail
            spans.append((text[s_idx:e_idx], s_idx, e_idx))
        pos = sep.end()
    tail = text[pos:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        trail = len(tail) - len(tail.rstrip())
        s_idx = pos + lead
        e_idx = pos + len(tail) - trail
        spans.append((text[s_idx:e_idx], s_idx, e_idx))
    return spans


def _escape_html_basic(text: str) -> str:
    """Mirror `sanitize_for_prompt_context` HTML escaping (`&`, `<`, `>`)."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _extract_verbatim_span_in_raw(
    raw_text: str,
    candidate: str,
    *,
    search_start: int = 0,
    search_end: Optional[int] = None,
) -> Optional[Tuple[str, int, int]]:
    """Return `(raw_text[start:end], start, end)` inside raw `[search_start:search_end]`."""
    text = str(raw_text or "")
    end = len(text) if search_end is None else min(len(text), search_end)
    region = text[search_start:end]
    cand_raw = _nfc(candidate).strip()
    if not cand_raw or not region:
        return None
    nfc_region, char_spans = _nfc_with_raw_spans(region)
    idx = nfc_region.find(cand_raw)
    if idx != -1:
        rel_start, rel_end = _slice_raw_for_nfc_span(region, char_spans, idx, idx + len(cand_raw))
        q_start = search_start + rel_start
        q_end = search_start + rel_end
        return text[q_start:q_end], q_start, q_end

    collapsed_cand = " ".join(cand_raw.split())
    parts: List[str] = []
    for tok in collapsed_cand.split(" "):
        if tok.isalpha() and len(tok) >= 4:
            parts.append(r"(?:\xad|-\s+)?".join(re.escape(ch) for ch in tok))
        else:
            parts.append(re.escape(tok))
    pat = r"\s+".join(parts)
    m = re.search(pat, nfc_region)
    if m:
        rel_start, rel_end = _slice_raw_for_nfc_span(region, char_spans, m.start(), m.end())
        q_start = search_start + rel_start
        q_end = search_start + rel_end
        return text[q_start:q_end], q_start, q_end
    return None


_MEAN_DOMAIN_NEGATION_RE = re.compile(
    r"(?:"
    r"(?:trung\s+bình\s+(?:mẫu|cộng)|sample\s+mean|arithmetic\s+(?:mean|average))\b[^.?!\n]{0,50}"
    r"(?:không\s+(?:phải\s+(?:là)?|bằng|được\s+(?:tính|định\s+nghĩa)\s+là|được\s+lấy)|chẳng\s+phải(?:\s+là)?|"
    r"is\s+not(?:\s+equal\s+to)?|was\s+not|≠|!=)|"
    r"\b(?:không|chưa|chẳng|đừng|chớ)\s+(?:được\s+)?(?:tính|xác\s+định|dùng|lấy|định\s+nghĩa)\s+"
    r"(?:trung\s+bình\s+(?:mẫu|cộng)|sample\s+mean)|"
    r"\b(?:không|chưa|chẳng|đừng|chớ|not|never)\s+(?:được\s+|nên\s+|phải\s+)?"
    r"(?:chia\s+(?:cho\s+)?n\b|divid(?:e|ed|ing)\s+by\s+n\b)|"
    r"\b(?:do\s+not|don't|never)\s+(?:compute|calculate|define|use)\s+(?:the\s+)?(?:sample\s+mean|arithmetic\s+(?:mean|average))|"
    r"(?:câu\s+hỏi\s+sai|khẳng\s+định\s+sai|sai\s*[:：]|không\s+còn\s+(?:là|đúng))"
    r")",
    re.IGNORECASE,
)

_MEAN_INVALID_RULE_SCOPE_RE = re.compile(
    r"(?:"
    r"\bn\s*(?:=|<=|≤|<|>=|≥|bằng|nhỏ\s+hơn(?:\s+hoặc\s+bằng)?|lớn\s+hơn\s+hoặc\s+bằng)\s*-\s*\d+\b|"
    r"\bn\s*(?:=|<=|≤|<|>=|≥|bằng|nhỏ\s+hơn(?:\s+hoặc\s+bằng)?|lớn\s+hơn\s+hoặc\s+bằng)\s*0\b|"
    r"\b0\s*(?:=|>=|≥|>)\s*n\b|"
    r"\bn\s+(?:là\s+số\s+)?âm\b|(?:bao\s+gồm|kể\s+cả)(?:\s+khi)?\s+n\s*=\s*0\b|"
    r"(?:chia\s*(?:cho\s*)?\(?\s*n\s*(?:[+\-−*/^]|bình\s+phương|trừ|cộng)|divided\s+by\s*\(?\s*n\s*(?:[+\-−*/^]|minus|plus|squared))|"
    r"(?:trung\s+bình\s+(?:cả\s+)?(?:quần|tổng)\s+thể|population\s+mean|"
    r"trung\s+bình\s+(?:có|theo)\s+trọng\s+số|weighted\s+(?:mean|average)|"
    r"trung\s+bình\s+(?:nhân|điều\s+hòa|cắt\s+bớt)|(?:geometric|harmonic|trimmed)\s+mean|"
    r"số\s+phức|số\s+ảo|complex\s+numbers?|imaginary\s+numbers?)"
    r")",
    re.IGNORECASE,
)

_MEAN_OVERCLAIM_PHRASE_RE = re.compile(
    r"(?:chứng\s+minh\s+(?:được\s+)?(?:quan\s+hệ\s+)?nhân\s+quả|"
    r"đại\s+diện\s+(?:cho\s+)?(?:cả\s+|toàn\s+bộ\s+)?quần\s+thể|"
    r"proves?\s+causation|represents?\s+the\s+(?:entire|whole)\s+population)",
    re.IGNORECASE,
)


def _sentence_has_positive_overclaim(sentence: str) -> bool:
    """Return True if sentence positively claims causation or full-population representation."""
    for m in _MEAN_OVERCLAIM_PHRASE_RE.finditer(sentence):
        prefix = sentence[: m.start()].casefold()
        if not re.search(
            r"\b(?:không|chưa|chẳng|not|never|nor|cannot|can't|does\s+not|doesn't|neither|without)\b",
            prefix,
        ):
            return True
    return False


def _mean_rule_is_negated_or_invalid_scope(para: str, matched_sentence: str) -> bool:
    """Validate that a sample-mean rule paragraph is neither negated nor invalid in domain/scope."""
    para_nfc = _nfc(para)
    sent_nfc = _nfc(matched_sentence)
    if _MEAN_DOMAIN_NEGATION_RE.search(sent_nfc) or _MEAN_DOMAIN_NEGATION_RE.search(para_nfc):
        return True
    if _MEAN_INVALID_RULE_SCOPE_RE.search(sent_nfc) or _MEAN_INVALID_RULE_SCOPE_RE.search(para_nfc):
        return True
    for s in re.split(r"(?<!\.\.)(?<=[.!?])\s+|\n+", para_nfc):
        if s.strip() and _sentence_has_positive_overclaim(s):
            return True
    return False


_ERRATUM_MARKER_RE = re.compile(
    r"(?:đính\s+chính|hiệu\s+đính|sửa\s+lỗi|thu\s+hồi|bác\s+bỏ|bãi\s+bỏ|"
    r"\berrat(?:a|um)\b|\bcorrigendum\b|\bcorrection\b|\bretract(?:ed|ion)\b|"
    r"(?:quy\s+tắc|định\s+nghĩa|công\s+thức|rule|definition|formula)\s+(?:nêu\s+)?"
    r"(?:trên|ở\s+trên|phía\s+trên|trước|above|previous)\b[^.?!\n]{0,60}"
    r"(?:là\s+)?(?:sai|không\s+(?:đúng|còn\s+đúng|chính\s+xác|áp\s+dụng)|"
    r"bị\s+(?:thu\s+hồi|bác\s+bỏ|hủy)|incorrect|wrong|invalid|superseded))",
    re.IGNORECASE,
)

_TOPIC_ERRATUM_CUES: Dict[str, re.Pattern[str]] = {
    "area": re.compile(r"(?:diện\s+tích|m²|cm²|area|square\s+met|quy\s+đổi|trên|above)", re.IGNORECASE),
    "mean": re.compile(r"(?:trung\s+bình|mẫu|sample\s+mean|arithmetic\s+mean|chia\s+(?:cho\s+)?n|divided\s+by\s+n|trên|above)", re.IGNORECASE),
    "entropy": re.compile(r"(?:entropy|shannon|log|ln|bit|nat|trên|above)", re.IGNORECASE),
    "taxi": re.compile(r"(?:bayes|taxi|cab|nhân\s+chứng|witness|trên|above)", re.IGNORECASE),
}


def _chunk_has_erratum_retracting_rule(text: str, topic: str) -> bool:
    """Return True if any paragraph in `text` issues an erratum/retraction affecting `topic`."""
    topic_cue = _TOPIC_ERRATUM_CUES.get(topic)
    for para, _, _ in _split_paragraphs_with_spans(text):
        folded = _fold_soft_hyphens(para)
        if not _ERRATUM_MARKER_RE.search(folded):
            continue
        if _RULE_INVALIDATION_RE.search(folded) or _MEAN_DOMAIN_NEGATION_RE.search(folded) or re.search(
            r"\b(?:sai|không\s+(?:đúng|chính\s+xác|còn\s+đúng)|hủy|bác\s+bỏ|thu\s+hồi|thay\s+(?:bằng|thế)|wrong|incorrect|invalid|retracted|superseded)\b",
            folded,
            re.IGNORECASE,
        ):
            if topic_cue is None or topic_cue.search(folded):
                return True
    return False


def _safe_text_matches_paragraph(
    raw_para: str,
    quote: str,
    safe_text: str,
    *,
    has_explicit_safe_text: bool,
    topic: str,
) -> bool:
    """Verify `safe_text` preserves an unredacted, unescaped/escaped verbatim copy of `raw_para` + `quote`."""
    if not has_explicit_safe_text:
        return True
    if not safe_text or not safe_text.strip():
        return False
    collapsed_raw = " ".join(_nfc(raw_para).split())
    escaped_raw = _escape_html_basic(collapsed_raw)
    collapsed_quote = " ".join(_nfc(quote).split())
    escaped_quote = _escape_html_basic(collapsed_quote)
    for sp, _, _ in _split_paragraphs_with_spans(safe_text):
        sp_nfc = _nfc(sp)
        if "[Bị vô hiệu hóa:" in sp_nfc or _INJECTION_RE.search(sp_nfc):
            continue
        sp_unesc = html.unescape(sp_nfc)
        if _paragraph_is_untrusted_or_negated(sp_unesc, sp_unesc) or _EXTRACTION_GAP_RE.search(sp_unesc):
            continue
        if topic == "mean" and _mean_rule_is_negated_or_invalid_scope(sp_unesc, sp_unesc):
            continue
        collapsed_sp = " ".join(sp_nfc.split())
        collapsed_sp_unesc = " ".join(sp_unesc.split())
        para_matches = (
            collapsed_sp == collapsed_raw
            or collapsed_sp == escaped_raw
            or collapsed_sp_unesc == collapsed_raw
        )
        quote_matches = (
            collapsed_quote in collapsed_sp
            or escaped_quote in collapsed_sp
            or collapsed_quote in collapsed_sp_unesc
        )
        if para_matches and quote_matches:
            return True
    return False


# ---------------------------------------------------------------------------
# Shared variable assignment extraction & residual conservative grammar helpers
# ---------------------------------------------------------------------------

_UNIT_SUFFIX_PAT = r"m²|cm²|km²|m³|cm³|kg|g|km|cm|mm|m|s|ms|phút|giờ|lít|%"
_VAR_TOKEN_STR = r"[A-Za-z](?:_?\d+)?(?![A-Za-zÀ-ỹ0-9_])"  # nosec B105

_VAR_ASSIGN_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,;(\[]))"
    r"(?:(?P<cue>(?:với|cho|biết(?:\s+rằng)?|khi|giả\s+sử|đặt|trong\s+đó|where|with|given|let|when|if))\s+)?"
    r"(?P<var>[A-Za-z](?:_?\d+)?)\s*"
    r"(?P<op>=|\b(?:bằng|là|equals?)\b)\s*"
    r"(?P<val>"
    r"[+-]?\d+\s+\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?|"
    r"[+-]?\d{1,3}(?:\s+\d{3})+(?:[.,]\d+)?|"
    r"[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?(?:\s*(?:%|phần\s+trăm|percent))?|"
    rf"{_VAR_TOKEN_STR}"
    r")"
    rf"(?:\s*(?P<unit>{_UNIT_SUFFIX_PAT}))?"
    r"(?=\s*(?:[,;.)\]]|\bvà\b|\band\b|\bthì\b|\bcho\b|\btính\b|\btìm\b|\bđổi\b|\bquy\s+đổi\b|\bchuyển\b|\bhỏi\b|\bnhân\b|\bbỏ\b|\bloại\b|\bthay\b|\bsửa\b|\bcó\b|\bsang\b|\bra\b|\bthành\b|$))",
    re.IGNORECASE,
)


def _extract_variable_assignments(
    query: str,
    *,
    reserved_names: Optional[set[str]] = None,
    allow_percent: bool = False,
) -> Tuple[Dict[str, Tuple[Fraction, Optional[str], str]], List[Tuple[int, int]], List[str], List[str]]:
    """Extract explicit variable assignments such as `x = 5`, `biết x = 2,5, y = 3`."""
    q = _nfc(query)
    reserved = {r.casefold() for r in (reserved_names or set())}
    raw_bindings: Dict[str, Tuple[str, Optional[str], str]] = {}
    spans: List[Tuple[int, int]] = []
    conflicts: List[str] = []

    for m in _VAR_ASSIGN_RE.finditer(q):
        var = m.group("var").strip()
        op = m.group("op").strip()
        cue = m.group("cue")
        raw_val = m.group("val").strip()
        unit = m.group("unit").strip() if m.group("unit") else None

        if var.casefold() in reserved:
            continue
        # Words like "là"/"bằng" require an explicit assignment cue or list punctuation before var
        prefix_ctx = q[max(0, m.start() - 16) : m.start()]
        if op != "=" and not cue and not re.search(r"(?:[,;(]|\bvà|\band|\bthì)\s*$", prefix_ctx, re.I):
            continue
        # Avoid matching unit definitions or digit-prefixed tokens like "2 m = 200 cm"
        if re.search(r"\d\s*$", prefix_ctx):
            continue
        # Skip single-letter English article "a" unless "=" is used or cue preceded it
        if var.casefold() == "a" and op != "=" and not cue:
            continue

        # Normalize percentage unit vs inline "%"
        if unit == "%":
            raw_val_eff = f"{raw_val}%"
            unit_eff: Optional[str] = "%"
        else:
            raw_val_eff = raw_val
            unit_eff = unit

        parsed = _parse_rational(raw_val_eff, allow_percent=(allow_percent or unit_eff == "%"))
        is_symbol_rhs = bool(re.fullmatch(r"[A-Za-z](?:_?\d+)?", raw_val))
        if parsed is None and not is_symbol_rhs:
            continue

        spans.append((m.start("var"), m.end()))
        if cue:
            spans.append((m.start("cue"), m.end("cue")))
        key = var
        if key in raw_bindings:
            prev_val, prev_unit, _ = raw_bindings[key]
            prev_parsed = _parse_rational(prev_val, allow_percent=(allow_percent or prev_unit == "%"))
            if parsed is not None and prev_parsed is not None:
                if parsed != prev_parsed or (prev_unit or "").lower() != (unit_eff or "").lower():
                    conflicts.append(f"{var} ({_format_conflict_value(prev_parsed)} vs {_format_conflict_value(parsed)})")
            elif prev_val != raw_val_eff:
                conflicts.append(f"{var} ({prev_val} vs {raw_val_eff})")
        raw_bindings[key] = (raw_val_eff, unit_eff, m.group(0).strip())

    resolved: Dict[str, Tuple[Fraction, Optional[str], str]] = {}
    unresolved: List[str] = []
    for var, (raw_val_eff, unit_eff, quote) in raw_bindings.items():
        cur = raw_val_eff
        cur_unit = unit_eff
        seen = {var}
        val: Optional[Fraction] = _parse_rational(cur, allow_percent=(allow_percent or cur_unit == "%"))
        while val is None and re.fullmatch(r"[A-Za-z](?:_?\d+)?", cur):
            if cur in seen or cur not in raw_bindings:
                break
            seen.add(cur)
            cur, next_unit, _ = raw_bindings[cur]
            cur_unit = cur_unit or next_unit
            val = _parse_rational(cur, allow_percent=(allow_percent or cur_unit == "%"))
        if val is not None:
            resolved[var] = (val, cur_unit, quote)
        else:
            unresolved.append(var)
    return resolved, spans, conflicts, unresolved


def _mask_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for lo, hi in spans:
        for idx in range(max(0, lo), min(len(chars), hi)):
            chars[idx] = " "
    return "".join(chars)


_BENIGN_SOURCE_REF_RE = re.compile(
    r"(?:(?:theo|dựa\s+(?:vào|trên)|căn\s+cứ(?:\s+vào)?|trong|tại|ở|thuộc|from|according\s+to|in|on|at)\s+)?"
    r"(?:bảng(?:\s+(?:quy\s+đổi|chuyển\s+đổi|số\s+liệu))?\s*)?"
    r"(?:(?:nist(?:\s+handbook\s*\d*|\s+sp\s*\d*)?|appendix\s*[a-z0-9]*|phụ\s+lục\s*[a-z0-9]*|mit(?:\s+[\d.a-z]+)?|lecture\s*\d*|handbook\s*\d*|bài\s+giảng|tài\s+liệu|sách|giáo\s+trình|slide|trang|tr\.|page|p\.|chương|chapter)\s*[#:\dA-Za-z.-]*(?:\s*(?:,|và|của|này|đó|trên|đã\s+chọn)\s*[A-Za-z0-9.-]*)*)",
    re.IGNORECASE,
)


def _strip_benign_scope_clauses(residual: str) -> str:
    cleaned = _BENIGN_SOURCE_REF_RE.sub(" ", residual)
    cleaned = re.sub(
        r"\b(?:hãy|vui\s+lòng|giúp\s+tôi|cho\s+tôi\s+biết|làm\s+ơn|please|can\s+you|could\s+you|"
        r"tính|tìm|xác\s+định|cho\s+biết|hỏi|đổi|quy\s+đổi|chuyển\s+đổi|convert|compute|calculate|find|evaluate|"
        r"kết\s+quả|giá\s+trị|đáp\s+án|bằng\s+bao\s+nhiêu|là\s+bao\s+nhiêu|bằng\s+mấy|là\s+mấy|"
        r"với|biết(?:\s+rằng)?|khi|cho|trong\s+đó|là|bằng|của|có|và|này|đó|được|ra|thành|sang)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    return " ".join(cleaned.split())


_RESIDUAL_OP_CUES_RE = re.compile(
    r"(?:\d|[+*×÷^=]|"
    r"\b(?:bỏ|loại(?:\s+bỏ)?|xóa|thêm|bớt|thay(?:\s+thế)?|sửa|nhân|chia|cộng|trừ|gấp|lần|nửa|"
    r"bình\s+phương|lập\s+phương|căn(?:\s+bậc)?|làm\s+tròn|ngoại\s+trừ|trừ\s+(?:ra|đi)|không\s+tính|"
    r"lớn\s+(?:hơn|nhất)|nhỏ\s+(?:hơn|nhất)|cao\s+(?:hơn|nhất)|thấp\s+(?:hơn|nhất)|cực\s+đại|cực\s+tiểu|"
    r"chỉ\s+(?:lấy|tính|xét)|giữ\s+lại|lọc|đầu\s+tiên|cuối\s+cùng|"
    r"sau\s+khi|trước\s+khi|rồi|sau\s+đó|tiếp\s+theo|trung\s+vị|yếu\s+vị|mốt|phương\s+sai|độ\s+lệch|"
    r"remove|removing|drop|dropping|exclude|excluding|except|omit|discard|without|only|filter|keep|"
    r"replace|add|multiply|divide|subtract|plus|minus|times|square|sqrt|round|after|before|"
    r"maximum|minimum|largest|smallest|highest|lowest)\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Source rule matchers (real-source-bound, polarity & context validated)
# ---------------------------------------------------------------------------

_SRC_M2_ALIAS = (
    r"(?:square\s+met(?:er|re)s?(?:\s*\(\s*(?:m²|m\^2|m2)\s*\))?|"
    r"met(?:er|re)s?\s+squared|"
    r"m²|m\^2|m2|mét\s+vuông|m\s+vuông|sq\.?\s*m\.?)"
)
_SRC_CM2_ALIAS = (
    r"(?:square\s+centimet(?:er|re)s?(?:\s*\(\s*(?:cm²|cm\^2|cm2)\s*\))?|"
    r"centimet(?:er|re)s?\s+squared|"
    r"cm²|cm\^2|cm2|centimet\s+vuông|xăng-ti-mét\s+vuông|cm\s+vuông|sq\.?\s*cm\.?)"
)
_SRC_10000_ALIAS = r"(?:10000|10[.,\s]?000|10\^\{?\+?4\}?|10⁴|1(?:\.0+)?\s*[eE]\+?0*4|1(?:\.0+)?\s*[×*x]\s*10\^\{?\+?4\}?)"
_SRC_0001_ALIAS = r"(?:0[.,]000\s*1|10\^\{?[−–-]4\}?|10⁻⁴|1(?:\.0+)?\s*[eE][−–-]0*4|1(?:\.0+)?\s*[×*x]\s*10(?:⁻⁴|\^\{?[−–-]4\}?))"

_AREA_RULE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # Direct or chained equality: 1 m² = ... = 10 000 cm²
    re.compile(
        rf"(?:^|\b)1\s*{_SRC_M2_ALIAS}\s*(?:=\s*[^=\n]+)*=\s*{_SRC_10000_ALIAS}\s*{_SRC_CM2_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    # Reverse equality: 10 000 cm² = 1 m²
    re.compile(
        rf"(?:^|\b){_SRC_10000_ALIAS}\s*{_SRC_CM2_ALIAS}\s*=\s*1\s*{_SRC_M2_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    # Direct inverse equality: 1 cm² = ... = 0.0001 m²
    re.compile(
        rf"(?:^|\b)1\s*{_SRC_CM2_ALIAS}\s*(?:=\s*[^=\n]+)*=\s*{_SRC_0001_ALIAS}\s*{_SRC_M2_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    # Tabular / NIST HB 44 Appendix C / NIST SP 811 rows (pipe, tab, or single/multi-space PDF columns)
    re.compile(
        rf"(?:^|\||\b)1\s*{_SRC_M2_ALIAS}(?:\s*\|\s*|\s+){_SRC_10000_ALIAS}\s*{_SRC_CM2_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|\||\b)1\s*{_SRC_CM2_ALIAS}(?:\s*\|\s*|\s+){_SRC_0001_ALIAS}\s*{_SRC_M2_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|\||\b){_SRC_10000_ALIAS}\s*{_SRC_CM2_ALIAS}(?:\s*\|\s*|\s+)1\s*{_SRC_M2_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_SRC_M2_ALIAS}(?:\s*\|\s*|\s+){_SRC_CM2_ALIAS}(?:\s*\|\s*|\s+){_SRC_10000_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_SRC_CM2_ALIAS}(?:\s*\|\s*|\s+){_SRC_M2_ALIAS}(?:\s*\|\s*|\s+){_SRC_0001_ALIAS}(?:\s*\(exactly\))?(?=\s|[.,;)|]|$)",
        re.IGNORECASE,
    ),
)

_AREA_BAD_RULE_RE = re.compile(
    r"(?<!không )(?<!dùng )(?<!not )(?<!never )"
    r"(?:"
    rf"1\s*{_SRC_M2_ALIAS}\s*(?:=\s*[^=\n]+)*=\s*(?:10|100|1000|1[.,\s]?000)\s*{_SRC_CM2_ALIAS}\b|"
    rf"1\s*{_SRC_CM2_ALIAS}\s*(?:=\s*[^=\n]+)*=\s*0[.,](?:1|01|001)\s*{_SRC_M2_ALIAS}\b|"
    rf"1\s*{_SRC_M2_ALIAS}(?:\s*\|\s*|\s+)(?:10|100|1000|1[.,\s]?000)\s*{_SRC_CM2_ALIAS}\b|"
    rf"1\s*{_SRC_CM2_ALIAS}(?:\s*\|\s*|\s+)0[.,](?:1|01|001)\s*{_SRC_M2_ALIAS}\b|"
    rf"\b{_SRC_CM2_ALIAS}(?:\s*\|\s*|\s+){_SRC_M2_ALIAS}(?:\s*\|\s*|\s+)(?:0[.,](?:1|01|001)|1(?:\.0+)?\s*[eE][−–-]0*[123])\b"
    r")",
    re.IGNORECASE,
)


def _group_area_entries(para: str) -> List[str]:
    """Group NIST-style continuation lines starting with '=' onto their subject entry."""
    lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
    entries: List[str] = []
    for ln in lines:
        if ln.startswith("=") and entries:
            entries[-1] = f"{entries[-1]} {ln}"
        elif entries and re.search(r"[A-Za-z]{2,}-\s*$", entries[-1]) and re.match(r"^[a-z]{2,}\b", ln):
            entries[-1] = f"{entries[-1]}\n{ln}"
        else:
            entries.append(ln)
    return entries if entries else [para.strip()]


_MEAN_RULE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:với\s+n\s+số\s+thực\b[^.?!\n]{0,80})?(?:trung\s+bình\s+mẫu|trung\s+bình\s+cộng)\s+"
        r"(?:là|=|bằng)\s+(?:tổng\s+(?:của\s+)?(?:tất\s+cả\s+)?các\s+giá\s+trị\s+chia\s+(?:cho\s+)?"
        r"(?:số\s+(?:lượng\s+)?giá\s+trị|n(?![\w*/^²³+\-−]|\s*(?:[+\-−*/^²³]|trừ|cộng|bình\s+phương|lập\s+phương))))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:the\s+)?mean\s+(?:is\s+)?(?:or\s+)?(?:the\s+)?arithmetic\s+average"
        r"(?:\s+of\s+the\s+(?:scores|values|numbers)\s+in\s+a\s+(?:data\s+set|set\s+of\s+data|sample))?"
        r"[^.?!\n]{0,30}(?:the\s+(?:total\s+)?sum\s+of\s+all\s+the\s+(?:scores|values|numbers)\s+divided\s+by\s+the\s+number\s+of\s+(?:scores|values|numbers))",
        re.IGNORECASE,
    ),
    re.compile(
        r"mean\s+the\s+arithmetic\s+average\s+of\s+the\s+scores\s+in\s+a\s+data\s+set,\s*"
        r"or\s+the\s+sum\s+of\s+all\s+the\s+scores\s+divided\s+by\s+the\s+number\s+of\s+scores",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:the\s+)?(?:total\s+)?sum\s+of\s+all\s+the\s+(?:scores|values|numbers)\s+divided\s+by\s+the\s+number\s+of\s+(?:scores|values|numbers)",
        re.IGNORECASE,
    ),
    re.compile(
        r"x\s*=\s*1\s*/?\s*n\s*\(\s*x1\s*\+\s*x2\s*\+\s*[·.]+\s*\+\s*xn\s*\)\s*"
        r"(?:and[^.?!\n]{0,120})?(?:called|known)[^.?!\n]{0,40}sample\s+mean",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:sample\s+mean|arithmetic\s+(?:mean|average))[^.?!\n]{0,80}"
        r"add\s+(?:all\s+)?(?:the\s+)?(?:scores|values|numbers)[^.?!\n]{0,40}divide\s+by\s+"
        r"(?:n(?![\w*/^²³+\-−]|\s*(?:[+\-−*/^²³]|minus|plus|squared))\b|the\s+number\s+of\s+(?:scores|values|numbers))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:trung\s+bình\s+(?:mẫu|cộng)|sample\s+mean)\b[^.?!\n]{0,60}"
        r"tổng[^.?!\n]{0,50}chia\s+(?:cho\s+)?"
        r"(?:n(?![\w*/^²³+\-−]|\s*(?:[+\-−*/^²³]|trừ|cộng|bình\s+phương|lập\s+phương))\b|số\s+(?:phần\s+tử|quan\s+sát|giá\s+trị))",
        re.IGNORECASE,
    ),
)

_ENTROPY_SHANNON_RE = re.compile(
    r"(?:entropy\s+shannon|shannon\s+entropy|entropy\s+(?:thông\s+tin|rời\s+rạc)|"
    r"(?:hàm\s+)?lượng\s+(?:thông\s+)?tin(?:\s+riêng)?\s+trung\s+bình|độ\s+bất\s+định\s+trung\s+bình|"
    r"h(?:\([a-z]\))?\s*=\s*[-−]\s*(?:[∑Σ]|sum(?:_(?:\{[a-z]\}|[a-z]))?)\s*p(?:\(x\)|[_\s]*[ix])?\s*(?:log\s*[₂2e]|ln))",
    re.IGNORECASE,
)
_ENTROPY_FORMULA_BIT_RE = re.compile(
    r"(?:[-−]\s*(?:[∑Σ]|sum(?:_(?:\{[a-z]\}|[a-z]))?)\s*p(?:\([xi]\)|[_\s]*[ix])?\s*log\s*[₂2]\s*\(?\s*p(?:\([xi]\)|[_\s]*[ix])?\s*\)?|"
    r"(?:[∑Σ]|sum(?:_(?:\{[a-z]\}|[a-z]))?)\s*p(?:\([xi]\)|[_\s]*[ix])?\s*log\s*[₂2]\s*\(\s*1\s*/\s*p(?:\([xi]\)|[_\s]*[ix])?\s*\))",
    re.IGNORECASE,
)
_ENTROPY_FORMULA_NAT_RE = re.compile(
    r"(?:[-−]\s*(?:[∑Σ]|sum(?:_(?:\{[a-z]\}|[a-z]))?)\s*p(?:\([xi]\)|[_\s]*[ix])?\s*(?:\\?ln|log\s*(?:_\{?e\}?|e))\s*\(?\s*p(?:\([xi]\)|[_\s]*[ix])?\s*\)?|"
    r"(?:[∑Σ]|sum(?:_(?:\{[a-z]\}|[a-z]))?)\s*p(?:\([xi]\)|[_\s]*[ix])?\s*(?:\\?ln|log\s*(?:_\{?e\}?|e))\s*\(\s*1\s*/\s*p(?:\([xi]\)|[_\s]*[ix])?\s*\))",
    re.IGNORECASE,
)
_ENTROPY_FORMULA_RE = re.compile(
    rf"(?:{_ENTROPY_FORMULA_BIT_RE.pattern}|{_ENTROPY_FORMULA_NAT_RE.pattern})",
    re.IGNORECASE,
)
_ENTROPY_THERMO_RE = re.compile(
    r"(?:nhiệt\s+động|thermodynamic|δq\s*/\s*t|Δs\s*=|chu\s+trình\s+thuận\s+nghịch|khí\s+lý\s+tưởng|đẳng\s+nhiệt|đoạn\s+nhiệt)",
    re.IGNORECASE,
)
_ENTROPY_ZERO_CONV_RE = re.compile(
    r"(?:0\s*[*·×]?\s*(?:log\s*[₂2e]?|ln)\s*\(?\s*0\s*\)?\s*=\s*0|quy\s+ước\s+0\s*(?:log|ln))",
    re.IGNORECASE,
)
_ENTROPY_POSITIVE_ONLY_RE = re.compile(
    r"(?:p[_\s]*i\s*>\s*0|0\s*<\s*p[_\s]*i|strictly\s+positive\s+probabilit)",
    re.IGNORECASE,
)

_TAXI_BAYES_RULES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"Hai\s+nguồn\s+thông\s+tin\s+này\s+có\s+thể\s+kết\s+hợp\s+với\s+nhau\s+qua\s+quy\s+tắc\s+Bayes(?=[.:\s(]|$)", re.IGNORECASE),
    re.compile(r"Đây\s+là\s+một\s+luận\s+đề\s+cơ\s+bản\s+của\s+kết\s+luận\s+Bayes\.", re.IGNORECASE),
    re.compile(r"Quy\s+tắc\s+của\s+Bayes\s+định\s+rõ\s+các\s+niềm\s+tin\s+trước\s+đó[^.?!\n]{0,160}kết\s+hợp\s+với\s+sự\s+chẩn\s+đoán", re.IGNORECASE),
    re.compile(r"P\(\s*([A-Z])\s*\|\s*([A-Z])\s*\)\s*=\s*\(?P\(\s*\2\s*\|\s*\1\s*\)\s*[*·×]?\s*P\(\s*\1\s*\)\)?\s*/\s*P\(\s*\2\s*\)", re.IGNORECASE),
    re.compile(r"quy\s+tắc\s+Bayes[^.?!\n]{0,120}(?:tỷ\s+lệ\s+gốc|base\s+rate)[^.?!\n]{0,120}nhân\s+chứng", re.IGNORECASE),
)


def _finalize_matched_rule(
    topic: str,
    prio: int,
    raw_text: str,
    raw_para: str,
    p_start: int,
    p_end: int,
    candidates: Sequence[str],
    safe_text: str,
    *,
    has_explicit_safe_text: bool,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[int, str, Dict[str, Any]]]:
    """Extract raw verbatim quote+offsets inside `[p_start:p_end]` and verify `safe_text` fidelity."""
    found: Optional[Tuple[str, int, int]] = None
    for cand in candidates:
        if cand:
            found = _extract_verbatim_span_in_raw(
                raw_text,
                cand,
                search_start=p_start,
                search_end=p_end,
            )
            if found is not None:
                break
    if found is None and topic == "mean":
        core_m = re.search(
            r"(?:the\s+)?(?:total\s+)?sum\s+of\s+all\s+the\s+(?:scores|values|numbers)\s+divided\s+by\s+the\s+number\s+of\s+(?:scores|values|numbers)",
            raw_para,
            re.IGNORECASE,
        )
        if core_m:
            q_start = p_start + core_m.start()
            q_end = p_start + core_m.end()
            found = (raw_text[q_start:q_end], q_start, q_end)
    if found is None:
        return None
    quote, q_start, q_end = found
    if not quote.strip():
        return None
    if not _safe_text_matches_paragraph(
        raw_para,
        quote,
        safe_text,
        has_explicit_safe_text=has_explicit_safe_text,
        topic=topic,
    ):
        return None
    rule_meta = dict(meta or {})
    rule_meta["quote_offsets"] = (q_start, q_end)
    return (prio, quote, rule_meta)


def _match_rule_in_chunk(topic: str, chunk: Dict[str, Any]) -> Optional[Tuple[int, str, Dict[str, Any]]]:
    """Return (priority, verbatim_quote, meta) if chunk cleanly affirms the topic rule, else None."""
    if not _chunk_is_safe(chunk):
        return None
    raw_text = str(chunk.get("text") or "")
    if not raw_text.strip():
        return None
    has_explicit_safe_text = "safe_text" in chunk and chunk.get("safe_text") is not None
    safe_text = str(chunk.get("safe_text")) if has_explicit_safe_text else raw_text
    if has_explicit_safe_text and not safe_text.strip():
        return None
    if _chunk_has_erratum_retracting_rule(raw_text, topic):
        return None
    if has_explicit_safe_text and _chunk_has_erratum_retracting_rule(html.unescape(safe_text), topic):
        return None
    para_spans = _split_paragraphs_with_spans(raw_text)

    if topic == "area":
        for para, p_start, p_end in para_spans:
            if _EXTRACTION_GAP_RE.search(para):
                continue
            entries = _group_area_entries(para)
            candidates: List[str] = list(entries)
            for idx in range(len(entries) - 1):
                candidates.append(f"{entries[idx]} {entries[idx + 1]}")
            for cand in candidates:
                folded = _fold_soft_hyphens(cand)
                if _AREA_BAD_RULE_RE.search(folded):
                    continue
                for prio, pat in enumerate(_AREA_RULE_PATTERNS):
                    m = pat.search(folded)
                    if not m:
                        continue
                    sentences = [s.strip() for s in re.split(r"(?<!\.\.)(?<=[.!?])\s+", folded) if s.strip()]
                    sent = next((s for s in sentences if pat.search(s)), folded)
                    if _paragraph_is_untrusted_or_negated(para, sent):
                        continue
                    finalized = _finalize_matched_rule(
                        topic,
                        prio,
                        raw_text,
                        para,
                        p_start,
                        p_end,
                        (sent, m.group(0), folded),
                        safe_text,
                        has_explicit_safe_text=has_explicit_safe_text,
                    )
                    if finalized is not None:
                        return finalized
        return None

    if topic == "mean":
        for para, p_start, p_end in para_spans:
            if _EXTRACTION_GAP_RE.search(para):
                continue
            folded = _fold_soft_hyphens(para)
            for prio, pat in enumerate(_MEAN_RULE_PATTERNS):
                m = pat.search(folded)
                if not m:
                    continue
                sentences = [s.strip() for s in re.split(r"(?<!\.\.)(?<=[.!?])\s+|\n(?=[a-z])", folded) if s.strip()]
                sent = next((s for s in sentences if pat.search(s)), m.group(0))
                if _paragraph_is_untrusted_or_negated(para, sent) or _mean_rule_is_negated_or_invalid_scope(para, sent):
                    continue
                finalized = _finalize_matched_rule(
                    topic,
                    prio,
                    raw_text,
                    para,
                    p_start,
                    p_end,
                    (sent, m.group(0)),
                    safe_text,
                    has_explicit_safe_text=has_explicit_safe_text,
                )
                if finalized is not None:
                    return finalized
        return None

    if topic == "entropy":
        for para, p_start, p_end in para_spans:
            if _EXTRACTION_GAP_RE.search(para):
                continue
            folded = _fold_soft_hyphens(para)
            if _ENTROPY_THERMO_RE.search(folded):
                continue
            if not (_ENTROPY_SHANNON_RE.search(folded) and _ENTROPY_FORMULA_RE.search(folded)):
                continue
            has_bit_formula = bool(_ENTROPY_FORMULA_BIT_RE.search(folded))
            has_nat_formula = bool(_ENTROPY_FORMULA_NAT_RE.search(folded))
            supports_bits = has_bit_formula and bool(re.search(r"\bbits?\b", folded, re.IGNORECASE))
            supports_nats = (has_nat_formula and bool(re.search(r"\bnats?\b", folded, re.IGNORECASE))) or (
                supports_bits
                and bool(re.search(r"\bnats?\b", folded, re.IGNORECASE))
                and bool(re.search(r"(?:1\s*nat\s*=|=\s*1\s*/\s*(?:ln|log\s*(?:_?e|ₑ))\s*\(?2\)?|\b(?:ln|log\s*(?:_?e|ₑ))\s*\(?2\)?)", folded, re.IGNORECASE))
            )
            if not (supports_bits or supports_nats):
                continue
            sentences = [s.strip() for s in re.split(r"(?<!\.\.)(?<=[.!?])\s+", folded) if s.strip()]
            sent = next((s for s in sentences if _ENTROPY_FORMULA_RE.search(s)), folded)
            if _paragraph_is_untrusted_or_negated(para, sent):
                continue
            finalized = _finalize_matched_rule(
                topic,
                1,
                raw_text,
                para,
                p_start,
                p_end,
                (sent, folded),
                safe_text,
                has_explicit_safe_text=has_explicit_safe_text,
                meta={
                    "zero_convention_supported": bool(_ENTROPY_ZERO_CONV_RE.search(folded))
                    and not bool(_ENTROPY_POSITIVE_ONLY_RE.search(folded)),
                    "supports_bits": supports_bits,
                    "supports_nats": supports_nats,
                },
            )
            if finalized is not None:
                return finalized
        return None

    if topic == "taxi":
        for para, p_start, p_end in para_spans:
            if _EXTRACTION_GAP_RE.search(para):
                continue
            folded = _fold_soft_hyphens(para)
            for prio, pat in enumerate(_TAXI_BAYES_RULES):
                m = pat.search(folded)
                if not m:
                    continue
                if prio == 3:
                    event_b = m.group(2)
                    if not re.search(rf"P\(\s*{re.escape(event_b)}\s*\)\s*>\s*0|0\s*<\s*P\(\s*{re.escape(event_b)}\s*\)", folded):
                        continue
                sentences = [s.strip() for s in re.split(r"(?<!\.\.)(?<=[.!?])\s+", folded) if s.strip()]
                sent = next((s for s in sentences if pat.search(s)), m.group(0))
                if _paragraph_is_untrusted_or_negated(para, sent):
                    continue
                finalized = _finalize_matched_rule(
                    topic,
                    prio,
                    raw_text,
                    para,
                    p_start,
                    p_end,
                    (sent, m.group(0)),
                    safe_text,
                    has_explicit_safe_text=has_explicit_safe_text,
                )
                if finalized is not None:
                    return finalized
        return None

    return None


def _entropy_requested_unit(query: str) -> str:
    ql = _nfc(query).casefold()
    wants_nat = bool(
        re.search(
            r"\b(?:nats?|ln|log_?e)\b|log\s*ₑ|cơ\s+số\s+e\b|base\s+e\b|l[oô]garit\s+tự\s+nhiên|logarithm\s+tự\s+nhiên|natural\s+log(?:arithm)?",
            ql,
        )
    )
    wants_bit = bool(re.search(r"\bbits?\b|\blog_?2\b|log₂|cơ\s+số\s+(?:2|hai)\b|base\s+(?:2|two)\b", ql))
    if wants_nat and wants_bit:
        return "both"
    if wants_nat:
        return "nat"
    return "bit"


def find_calc_source(
    topic: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    query: str = "",
) -> Optional[Dict[str, Any]]:
    """Select the highest-priority verified source chunk supporting `topic`."""
    requested_page = _extract_requested_page(query) if query else None
    strict_page = bool(query and requested_page is not None and (
        _has_explicit_source_page_scope(query)
        or any(c.get("page_num") == requested_page for c in (chunks or ()))
    ))
    wants_nat = (topic == "entropy" and bool(query) and _entropy_requested_unit(query) == "nat")
    best: Optional[Tuple[Tuple[int, int, int, int], Dict[str, Any]]] = None
    for idx, chunk in enumerate(chunks or ()):
        if strict_page and chunk.get("page_num") != requested_page:
            continue
        matched = _match_rule_in_chunk(topic, chunk)
        if matched is None:
            continue
        prio, rule_quote, meta = matched
        page_bonus = 0 if (requested_page is not None and chunk.get("page_num") == requested_page) else 1
        unit_bonus = 0 if (not wants_nat or meta.get("supports_nats")) else 1
        rank_key = (page_bonus, unit_bonus, prio, idx)
        if best is None or rank_key < best[0]:
            best = (rank_key, {**chunk, "rule_quote": rule_quote, "_rule_meta": meta})
    return best[1] if best is not None else None


def has_exact_calc_source(
    topic: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    query: str = "",
) -> bool:
    """Return True when `chunks` includes a source matching the topic and requested unit."""
    src = find_calc_source(topic, chunks, query=query)
    if src is None:
        return False
    if topic == "entropy" and query and _entropy_requested_unit(query) == "nat":
        return bool((src.get("_rule_meta") or {}).get("supports_nats"))
    return True


# ---------------------------------------------------------------------------
# Intent classification (before retrieval) & domain solvers
# ---------------------------------------------------------------------------

_CONCEPTUAL_QUERY_RE = re.compile(
    r"(?:^\s*(?:tại\s+sao|vì\s+sao|so\s+sánh|phân\s+biệt|giải\s+thích\s+(?:ý\s+nghĩa|nguyên\s+nhân|tại\s+sao|vì\s+sao|cách\s+đổi|cách\s+tính)|"
    r"tóm\s+tắt|nêu\s+(?:định\s+nghĩa|khái\s+niệm|ý\s+nghĩa|quy\s+tắc)|what\s+is|define|compare|why\s+do)\b|"
    r"\b(?:là\s+gì|có\s+nghĩa\s+là\s+gì|khác\s+gì\s+với|khác\s+nhau\s+(?:như\s+thế\s+nào|thế\s+nào)|"
    r"đúng\s+hay\s+sai|có\s+đúng\s+không|true\s+or\s+false)\s*[?!.]*$)",
    re.IGNORECASE,
)

_AREA_IN_SCOPE_UNIT_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_/])(?:m²|m\^2|m2|cm²|cm\^2|cm2)(?![A-Za-z0-9_/])|"
    r"\b(?:mét\s+vuông|m\s+vuông|centimet\s+vuông|centimetres?\s+vuông|xăng-ti-mét\s+vuông|cm\s+vuông|"
    r"square\s+met(?:er|re)s?|square\s+centimet(?:er|re)s?|sq\.?\s*m\.?|sq\.?\s*cm\.?)\b)",
    re.IGNORECASE,
)
_AREA_OUT_OF_SCOPE_RE = re.compile(
    r"(?:\b(?:tại\s+sao|vì\s+sao|giải\s+thích|so\s+sánh|phân\s+biệt|đọc\s+bảng|quy\s+định\s+gì|"
    r"có\s+đúng\s+không|đúng\s+hay\s+sai|true\s+or\s+false|"
    r"tích\s+phân|đạo\s+hàm|tốc\s+độ\s+tăng|đổi\s+biến|tọa\s+độ\s+cực|"
    r"hình\s+(?:tròn|chữ\s+nhật|vuông|thang)|tam\s+giác|mặt\s+cầu|bán\s+kính|chu\s+vi|"
    r"rồi\s+(?:cộng|trừ|nhân|chia)|cộng\s+thêm|và\s+(?:sang|ra|thành))\b|"
    r"\d\s*(?:m|cm|mm|dm|km)\s*[×x*]\s*\d\s*(?:m|cm|mm|dm|km)\b|"
    r"(?:[A-Za-zÀ-ỹ]+(?:\^\d+|²|³)?\s*/\s*(?:m²|m\^2|m2|cm²|cm\^2|cm2|s²|s\^2|s2)|"
    r"(?:m²|m\^2|m2|cm²|cm\^2|cm2)\s*/\s*[A-Za-zÀ-ỹ]+))",
    re.IGNORECASE,
)


def _looks_like_area_intent(q: str) -> bool:
    ql = _nfc(q).casefold()
    if _CONCEPTUAL_QUERY_RE.search(ql):
        return False
    if _AREA_OUT_OF_SCOPE_RE.search(ql):
        return False
    ql_clean = re.sub(
        r"\b[A-Za-zÀ-ỹ]+(?:\^\d+|²|³)?\s*/\s*[A-Za-zÀ-ỹ]+(?:\^\d+|²|³)?\b",
        " ",
        ql,
    )
    if not _AREA_IN_SCOPE_UNIT_RE.search(ql_clean):
        return False
    has_convert_verb = bool(re.search(
        r"\b(?:đổi|quy\s+đổi|chuyển(?:\s+đổi)?|convert)\b|=\s*\?|"
        r"(?:bằng|tương\s+đương|là)\s+bao\s+nhiêu\s+"
        r"(?:m²|cm²|m\^2|cm\^2|m2|cm2|mét\s+vuông|m\s+vuông|centimet\s+vuông|xăng-ti-mét\s+vuông|cm\s+vuông|"
        r"square\s+met(?:er|re)s?|square\s+centimet(?:er|re)s?|cm|m|cm³|m³)",
        ql_clean,
    ))
    if has_convert_verb:
        return True
    if re.search(r"\b(?:sang|ra|thành|to|into)\b", ql_clean):
        return True
    return False


_MEAN_COMPOUND_OTHER_STATS_RE = re.compile(
    r"\b(?:median|trung\s+vị|mode|yếu\s+vị|mốt|phương\s+sai|variance|độ\s+lệch\s+chuẩn|standard\s+deviation|"
    r"stdev|std\s+dev|khoảng\s+biến\s+thiên|tứ\s+phân\s+vị|quartiles?|percentiles?|bách\s+phân\s+vị|\biqr\b|"
    r"geometric\s+mean|trung\s+bình\s+nhân|harmonic\s+mean|trung\s+bình\s+điều\s+hòa|"
    r"định\s+lý\s+giá\s+trị\s+trung\s+bình|mean\s+value\s+theorem|lagrange|rolle|cauchy|"
    r"covariance|hiệp\s+phương\s+sai|tổng\s+bình\s+phương|sum\s+of\s+squares)\b",
    re.IGNORECASE,
)


def _is_example_vs_actual_sample_contrast(q: str) -> Optional[str]:
    """Extract actual sample inside `[...]` when contrasted explicitly with a book example."""
    arrays = list(re.finditer(r"\[([^\]]*)\]", _nfc(q)))
    if len(arrays) != 2:
        return None
    actual = re.search(r"(?:mẫu|dữ\s+liệu)\s+thực\s+tế\s*(?:là|:)?\s*\[([^\]]*)\]", _nfc(q), re.I)
    if actual and re.search(r"\bví\s+dụ\b", q[: actual.start()], re.I):
        return actual.group(1)
    return None


def _looks_like_mean_intent(q: str) -> bool:
    ql = _nfc(q).casefold()
    if _MEAN_COMPOUND_OTHER_STATS_RE.search(ql):
        return False
    if len(re.findall(r"\[[^\]]*\]", ql)) > 1 and _is_example_vs_actual_sample_contrast(q) is None:
        return False
    if re.search(r"\b(?:so\s+sánh|phân\s+biệt|compare|contrast|tại\s+sao|vì\s+sao|khác\s+gì|khác\s+nhau)\b", ql):
        return False
    has_mean_term = bool(re.search(
        r"(?:trung\s+bình\s+(?:mẫu|cộng|có\s+trọng\s+số|theo\s+trọng\s+số|(?:cả\s+)?(?:quần|tổng)\s+thể)|"
        r"giá\s+trị\s+trung\s+bình|số\s+trung\s+bình|"
        r"(?:sample|population|arithmetic|weighted)\s+(?:mean|average)|\bmean\b)",
        ql,
    ))
    if not has_mean_term:
        return False
    if _CONCEPTUAL_QUERY_RE.search(ql) and not re.search(r"\[[^\]]*\]|\b(?:tính|tìm|calculate|compute|find)\b", ql):
        return False
    if (
        re.search(r"\bcó\s+[^?!.]{1,120}\b(?:không|chưa|hay\s+không)\s*[?!.]*$", ql)
        and not re.search(r"\[[^\]]*\]|\b(?:tính|tìm|xác\s+định|calculate|compute|find|evaluate|bao\s+nhiêu|mấy)\b|\d", ql)
    ):
        return False
    has_calc_cue = bool(re.search(
        r"\b(?:tính|tìm|xác\s+định|cho\s+biết|calculate|compute|find|evaluate)\b|"
        r"(?:bằng|là)\s+(?:bao\s+nhiêu|mấy)|=\s*\?|\[[^\]]*\]|"
        r"\bmẫu\s+(?:gồm|có|là|:|[+-]?\d|\[)|"
        r"\b(?:dãy(?:\s+số)?|các\s+(?:số|giá\s+trị)|(?:hai|ba|bốn|năm|\d+)\s+số)\b",
        ql,
    ))
    return has_calc_cue


_ENTROPY_VI_INFO_WORDING_RE = re.compile(
    r"(?:(?:hàm\s+)?lượng\s+(?:thông\s+)?tin(?:\s+riêng)?\s+trung\s+bình|độ\s+bất\s+định\s+trung\s+bình)",
    re.IGNORECASE,
)


def _looks_like_entropy_intent(q: str) -> bool:
    ql = _nfc(q).casefold()
    if "entropy" not in ql and not _ENTROPY_VI_INFO_WORDING_RE.search(ql):
        return False
    has_dist_bracket = bool(re.search(r"\[[^\]]*\]", ql))
    if _ENTROPY_THERMO_RE.search(ql) and not has_dist_bracket and not re.search(
        r"(?:shannon|\bbit\b|\bnat\b|phân\s+phối|xác\s+suất|lượng\s+(?:thông\s+)?tin)",
        ql,
    ):
        return False
    if _CONCEPTUAL_QUERY_RE.search(ql) and not re.search(r"\[[^\]]*\]|\b(?:tính|tìm|calculate|compute)\b", ql):
        return False
    return bool(re.search(
        r"\b(?:tính|tìm|xác\s+định|calculate|compute|find)\b|(?:bằng|là)\s+(?:bao\s+nhiêu|mấy)|\[[^\]]*\]",
        ql,
    ))


def _looks_like_taxi_intent(q: str) -> bool:
    ql = _nfc(q).casefold()
    has_taxi_color_context = bool(
        re.search(r"(?:\b(?:blue|green)\b|xanh\s+(?:nước\s+biển|dương|da\s+trời|lá(?:\s+cây)?|lục)|màu\s+xanh)", ql)
        and re.search(
            r"(?:nhân\s+chứng|lời\s+khai|hệ\s+số\s+gốc|bayes|\b(?:cabs?|taxis?|(?:eye)?witness(?:es)?|testimony|base\s+rates?)\b)",
            ql,
        )
    )
    has_taxi = bool(re.search(r"\btaxis?\b", ql)) or has_taxi_color_context
    if not has_taxi:
        return False
    if _CONCEPTUAL_QUERY_RE.search(ql) and not re.search(
        r"(?:\d+\s*(?:%|/\s*\d+)|cứ\s+\d+|lời\s+khai|nhân\s+chứng|xác\s+suất|khả\s+năng|\b(?:witness|probability|likely|chance)\b)",
        ql,
    ):
        return False
    if re.search(
        r"(?:\b(?:ý\s+nghĩa|bài\s+học|so\s+sánh|phân\s+biệt\s+(?:giữa|hai\s+(?:dạng|bài\s+toán|loại)|hệ\s+số\s+gốc)|khác\s+biệt|khuôn\s+mẫu\s+nhân\s+quả)\b|"
        r"\b(?:vì\s+sao|tại\s+sao)\s+(?:người\s+ta|mọi\s+người|nhiều\s+người|đáp\s+án|kết\s+quả)\b|"
        r"\b(?:why\s+do\s+(?:people|humans)|meaning\s+of|base[\s-]+rate\s+(?:fallacy|neglect))\b)",
        ql,
    ) and not re.search(
        r"\b(?:tính|chưa\s+có\s+lời\s+khai|không\s+có\s+lời\s+khai|calculate|compute|find)\b",
        ql,
    ):
        return False
    return bool(re.search(
        r"(?:xác\s+suất|khả\s+năng|p\s*\(|nhân\s+chứng|lời\s+khai|bayes|bao\s+nhiêu\s+phần\s+trăm|chiếm\s+\d+|cứ\s+\d+|tỷ\s+lệ|witness|cab|probability|likely|chance)",
        ql,
    ))


def _is_pure_taxi_source_lookup(q: str) -> bool:
    """Return True when query asks for the textbook's own taxi result without user parameters."""
    has_source_ref = bool(
        re.search(r"(?:theo|trong|của|dựa\s+(?:vào|trên))\s+[^.?!\n]{0,40}\b(?:sách|tài\s+liệu|trang|chương|ví\s+dụ|kahneman)\b", q, re.I)
    )
    if not has_source_ref:
        return False
    has_witness_statement = bool(
        _TAXI_OBS_RE.search(q)
        or _TAXI_OBS_OR_RE.search(q)
        or re.search(
            r"(?:nhân\s+chứng|người\s+làm\s+chứng|witness)\s+(?:nói|báo|khai|nhận\s+diện|bảo|xác\s+nhận|thấy|nhìn\s+thấy|says?|reports?|identifies|saw)\b",
            q,
            re.I,
        )
    )
    if has_witness_statement:
        return False
    has_user_params_or_override = bool(
        re.search(
            r"[%/]|"
            r"\b(?:cứ|trong(?:\s+số)?)\s+\d+\s+(?:chiếc\s+|xe\s+)?(?:taxi|cab)|"
            r"\b\d+\s*(?:phần\s+trăm|percent|:)\s*\d*|"
            r"\b(?:thay|đổi|sửa|giả\s+sử|giả\s+định|giả\s+thiết|chiếm|gấp\s+\d+|chưa\s+có\s+lời\s+khai|không\s+có\s+nhân\s+chứng|chưa\s+(?:khai|báo|nói))\b",
            q,
            re.I,
        )
    )
    return not has_user_params_or_override


_RETRIEVAL_QUERIES: Dict[str, str] = {
    "area": "đổi đơn vị diện tích Units of Area square meter square centimeter 1 m² = 10000 cm² mét vuông",
    "mean": "trung bình mẫu trung bình cộng arithmetic mean arithmetic average sample mean sum of all the scores divided by the number of scores",
    "entropy": "entropy Shannon lượng tin trung bình lượng thông tin trung bình rời rạc discrete probability distribution log2 ln bit nat xác suất",
    "taxi": "quy tắc Bayes nhân chứng hệ số gốc xe taxi Green Blue",
}


def classify_calc_query(
    query: str,
    *,
    enabled_topics: Optional[Mapping[str, bool]] = None,
) -> Optional[CalcIntent]:
    """Classify a query into an enabled deterministic calculation topic, if applicable."""
    q = _nfc(query).strip()
    if not q or len(q) > 4000:
        return None
    # Delegate mixed compute+explain/extra requests genuinely to normal RAG
    if re.search(r"\bvà\s+(?:giải\s+thích|tính\s+thêm|tính\s+cả|nêu\s+ý\s+nghĩa)\b|\bkèm\s+giải\s+thích\b", q, re.I):
        return None
    if _looks_like_taxi_intent(q) and _is_pure_taxi_source_lookup(q):
        return None

    enabled = resolve_enabled_calc_topics(enabled_topics)
    requested_page = _extract_requested_page(q)

    checks = (
        ("taxi", _looks_like_taxi_intent),
        ("area", _looks_like_area_intent),
        ("entropy", _looks_like_entropy_intent),
        ("mean", _looks_like_mean_intent),
    )
    for topic, predicate in checks:
        if enabled.get(topic, False) and predicate(q):
            return CalcIntent(
                topic=topic,
                retrieval_query=_RETRIEVAL_QUERIES[topic],
                self_contained=True,
                requested_page=requested_page,
            )
    return None


# ---------------------------------------------------------------------------
# Topic 1: Area conversion
# ---------------------------------------------------------------------------

_UNIT_CANON: Tuple[Tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^(?:m²|m\^2|m2|mét\s+vuông|m\s+vuông|square\s+met(?:er|re)s?|met(?:er|re)s?\s+squared|sq\.?\s*m\.?)$", re.I), "m²", "area"),
    (re.compile(r"^(?:cm²|cm\^2|cm2|centimet\s+vuông|centimetres?\s+vuông|xăng-ti-mét\s+vuông|cm\s+vuông|square\s+centimet(?:er|re)s?|centimet(?:er|re)s?\s+squared|sq\.?\s*cm\.?)$", re.I), "cm²", "area"),
    (
        re.compile(
            r"^(?:km²|km\^2|km2|dm²|dm\^2|dm2|mm²|mm\^2|mm2|"
            r"ft²|ft\^2|ft2|in²|in\^2|in2|yd²|yd\^2|yd2|mi²|mi\^2|mi2|"
            r"square\s+(?:kilomet(?:er|re)s?|decimet(?:er|re)s?|millimet(?:er|re)s?|foot|feet|inch(?:es)?|yards?|miles?)|"
            r"sq\.?\s*(?:km|dm|mm|ft|in|yd|mi)\.?|ha|hecta|hectares?|acres?|ares?|centares?|mẫu\s+anh)$",
            re.I,
        ),
        "other_area",
        "area",
    ),
    (
        re.compile(
            r"^(?:m³|m\^3|m3|cm³|cm\^3|cm3|dm³|dm\^3|dm3|mm³|mm\^3|mm3|km³|km\^3|km3|ft³|ft\^3|ft3|"
            r"mét\s+khối|xăng-ti-mét\s+khối|cubic\s+(?:met(?:er|re)s?|centimet(?:er|re)s?|foot|feet)|cu\.?\s*ft\.?|"
            r"lít|liters?|litres?|ml|cc|gallons?|gal|l)$",
            re.I,
        ),
        "volume",
        "volume",
    ),
    (
        re.compile(
            r"^(?:m|mét|met(?:er|re)s?|cm|centimet|centimet(?:er|re)s?|xăng-ti-mét|"
            r"mm|millimet(?:er|re)s?|dm|decimet(?:er|re)s?|km|kilomet(?:er|re)s?|kilomet|"
            r"inch(?:es)?|in|foot|feet|ft|yards?|yd|miles?|mi)$",
            re.I,
        ),
        "length",
        "length",
    ),
    (re.compile(r"^(?:kg|kilograms?|g|gam|grams?|mg|tấn|tons?|tonnes?|lb|pounds?|oz|ounces?)$", re.I), "mass", "mass"),
    (re.compile(r"^(?:giờ|hours?|hr|phút|minutes?|min|giây|seconds?|sec|s)$", re.I), "time", "time"),
)

_UNIT_TOKEN_PATTERN = (  # nosec B105
    r"m²|m\^2|m2|cm²|cm\^2|cm2|dm²|dm\^2|dm2|mm²|mm\^2|mm2|km²|km\^2|km2|"
    r"ft²|ft\^2|ft2|in²|in\^2|in2|yd²|yd\^2|yd2|mi²|mi\^2|mi2|"
    r"m³|m\^3|m3|cm³|cm\^3|cm3|dm³|dm\^3|dm3|mm³|mm\^3|mm3|km³|km\^3|km3|ft³|ft\^3|ft3|"
    r"mét\s+vuông|m\s+vuông|centimet\s+vuông|centimetres?\s+vuông|xăng-ti-mét\s+vuông|cm\s+vuông|"
    r"mét\s+khối|xăng-ti-mét\s+khối|"
    r"square\s+centimet(?:er|re)s?|square\s+met(?:er|re)s?|square\s+kilomet(?:er|re)s?|"
    r"square\s+decimet(?:er|re)s?|square\s+millimet(?:er|re)s?|"
    r"square\s+(?:foot|feet|inch(?:es)?|yards?|miles?)|"
    r"met(?:er|re)s?\s+squared|centimet(?:er|re)s?\s+squared|"
    r"cubic\s+(?:met(?:er|re)s?|centimet(?:er|re)s?|foot|feet)|"
    r"sq\.?\s*(?:cm|km|dm|mm|ft|in|yd|mi|m)\.?|cu\.?\s*ft\.?|"
    r"xăng-ti-mét|centimet(?:er|re)?s?|millimet(?:er|re)s?|decimet(?:er|re)s?|kilomet(?:er|re)?s?|kilomet|"
    r"met(?:er|re)s?|mét|hectares?|hecta|acres?|centares?|ares?|mẫu\s+anh|"
    r"liters?|litres?|lít|gallons?|gal|ml|cc|"
    r"kilograms?|grams?|gam|tấn|tonnes?|tons?|pounds?|ounces?|lb|oz|"
    r"hours?|minutes?|seconds?|giờ|phút|giây|hr|min|sec|"
    r"inch(?:es)?|foot|feet|yards?|miles?|kg|km|dm|cm|mm|ft|yd|mi|ha|in|m|g|l|s"
)

_AREA_VAL_PATTERN = (
    r"(?P<val>"
    r"\(\s*[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?\s*\)|"
    r"[+-]?\d+\s+\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?|"
    r"[+-]?\d{1,3}(?:\s+\d{3})+(?:[.,]\d+)?|"
    r"[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|"
    r"[A-Za-z](?:_?\d+)?"
    r")"
)


def _canonical_unit(raw: str) -> Tuple[str, str]:
    cleaned = " ".join(_nfc(raw).strip().split())
    for pat, canon, dim in _UNIT_CANON:
        if pat.fullmatch(cleaned):
            return (cleaned if canon in {"other_area", "volume", "length", "mass", "time"} else canon), dim
    return cleaned, "unknown"


def _verify_area_arithmetic(n: Fraction, scale: Fraction, out: Fraction) -> Dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 40
        n_dec = Decimal(n.numerator) / Decimal(n.denominator)
        s_dec = Decimal(scale.numerator) / Decimal(scale.denominator)
        indep = n_dec * s_dec
        out_dec = Decimal(out.numerator) / Decimal(out.denominator)
        diff = abs(out_dec - indep)
        roundtrip_ok = (out / scale == n)
    verified = bool(diff < Decimal("1e-24") and roundtrip_ok)
    return {
        "method": "decimal_independent_multiply_and_roundtrip",
        "value": _format_decimal_clean(indep, sig_digits=12),
        "verified": verified,
        "invariants": {"roundtrip_ok": roundtrip_ok, "non_negative": n >= 0},
    }


def _parse_area_query(q: str) -> Tuple[Optional[Dict[str, Any]], Optional[CalcOutcome]]:
    """Parse and validate an area conversion query independently of rule lookup."""
    if re.search(r"(?:giả\s+sử|giả\s+định|dùng\s+hệ\s+số|với\s+1\s*m²\s*=)\s*(?:1\s*m²\s*=\s*)?(?:10|100|1000)\b", q, re.I):
        return None, CalcOutcome(
            topic="area",
            status="invalid",
            answer="Giả định hệ số đổi trong câu hỏi mâu thuẫn với quy tắc nguồn (1 m² = 10000 cm²); không tính theo hệ số sai.",
            reason_code="contradictory_assumption",
            ledger={"calls": 0, "rule": "area", "value": "contradictory_assumption"},
        )

    if re.search(
        r"\b[A-Za-zÀ-ỹ]+(?:\^\d+|²|³)?\s*/\s*(?:m²|m\^2|m2|cm²|cm\^2|cm2|s²|s\^2|s2)\b|"
        r"(?:m²|m\^2|m2|cm²|cm\^2|cm2)\s*/\s*[A-Za-zÀ-ỹ]+\b",
        q,
        re.IGNORECASE,
    ):
        return None, CalcOutcome(
            topic="area",
            status="invalid",
            answer="Câu hỏi dùng đơn vị ghép (như kg/m² hoặc m²/s), không phải phép đổi đơn vị diện tích thuần túy (m² ↔ cm²).",
            reason_code="dimension_mismatch",
            ledger={"calls": 0, "rule": "area", "value": "dimension_mismatch"},
        )

    assignments, assign_spans, assign_conflicts, _ = _extract_variable_assignments(q)
    if assign_conflicts:
        return None, CalcOutcome(
            topic="area",
            status="clarify",
            answer=f"Giá trị biến được gán mâu thuẫn nhau: {', '.join(assign_conflicts)}.",
            reason_code="conflicting_parameters",
            ledger={"calls": 0, "rule": "area", "value": "conflicting_parameters"},
        )

    q_for_conv = _mask_spans(q, assign_spans)
    conv_re = re.compile(
        rf"(?:^|\b|(?<=[\s:(]))(?:hãy\s+)?(?:đổi|quy\s+đổi|chuyển(?:\s+đổi)?|convert)?\s*"
        rf"(?:từ\s+)?(?:{_AREA_VAL_PATTERN}\s*(?:từ\s+)?)?(?P<src>{_UNIT_TOKEN_PATTERN})"
        rf"(?:\s+(?:(?:đổi|quy\s+đổi|chuyển(?:\s+đổi)?)\s+)?(?:sang|ra|thành|to|into|(?:bằng|tương\s+đương|là)\s+bao\s+nhiêu)|\s*->\s*|\s*=\s*\??\s*)"
        rf"\s*(?P<dst>{_UNIT_TOKEN_PATTERN})(?=\s|[?.!,;)]|$)",
        re.IGNORECASE,
    )
    m = conv_re.search(q_for_conv)
    if not m:
        only_src = re.search(
            rf"(?:(?:đổi|quy\s+đổi|chuyển(?:\s+đổi)?|convert)\s+)?(?:từ\s+)?(?:{_AREA_VAL_PATTERN}\s*(?:từ\s+)?)?(?P<src>{_UNIT_TOKEN_PATTERN})"
            rf"(?:\s*=\s*\?|\s*(?=[?.!]|$))",
            q_for_conv,
            re.I,
        )
        has_src_cue = bool(only_src and re.search(r"(?:đổi|quy\s+đổi|chuyển(?:\s+đổi)?|convert|=\s*\?)", q_for_conv, re.I))
        if only_src and has_src_cue:
            raw_val = (only_src.group("val") or "").strip()
            src_canon, src_dim = _canonical_unit(only_src.group("src"))
            if src_dim != "area":
                return None, CalcOutcome(
                    topic="area",
                    status="invalid",
                    answer=f"Đơn vị nguồn «{only_src.group('src')}» thuộc thứ nguyên {src_dim}, không phải đơn vị diện tích (m² hoặc cm²).",
                    reason_code="dimension_mismatch",
                    ledger={"calls": 0, "rule": "area", "value": "dimension_mismatch"},
                )
            if raw_val and re.fullmatch(r"[A-Za-z](?:_?\d+)?", raw_val) and raw_val not in assignments:
                return None, CalcOutcome(
                    topic="area",
                    status="clarify",
                    answer=f"Thiếu giá trị số cụ thể cho biến {raw_val} và thiếu đơn vị đích (m² hoặc cm²).",
                    reason_code="missing_variable_and_target",
                    ledger={"calls": 0, "rule": "area", "value": "clarify"},
                )
            return None, CalcOutcome(
                topic="area",
                status="clarify",
                answer="Cần nêu rõ đơn vị đích muốn đổi sang (m² hoặc cm²).",
                reason_code="missing_target_unit",
                ledger={"calls": 0, "rule": "area", "value": "clarify"},
            )
        return None, CalcOutcome(
            topic="area",
            status="clarify",
            answer="Chưa đủ dữ kiện để đổi diện tích: cần giá trị số không âm, đơn vị nguồn (m² hoặc cm²) và đơn vị đích.",
            reason_code="incomplete_area_query",
            ledger={"calls": 0, "rule": "area", "value": "clarify"},
        )

    raw_val = (m.group("val") or "").strip()
    src_raw, dst_raw = m.group("src").strip(), m.group("dst").strip()
    src_canon, src_dim = _canonical_unit(src_raw)
    dst_canon, dst_dim = _canonical_unit(dst_raw)

    if src_dim != "area" or dst_dim != "area":
        return None, CalcOutcome(
            topic="area",
            status="invalid",
            answer=f"Không thể đổi giữa «{src_raw}» ({src_dim}) và «{dst_raw}» ({dst_dim}) do khác thứ nguyên; phép đổi diện tích chỉ áp dụng cho đơn vị diện tích (m² ↔ cm²).",
            reason_code="dimension_mismatch",
            ledger={"calls": 0, "rule": "area", "value": "dimension_mismatch"},
        )

    if src_canon not in {"m²", "cm²"} or dst_canon not in {"m²", "cm²"}:
        return None, CalcOutcome(
            topic="area",
            status="invalid",
            answer=f"Quy tắc trong tài liệu chỉ xác nhận đổi giữa m² và cm² (1 m² = 10000 cm²), chưa có hệ số cho «{src_raw}» / «{dst_raw}».",
            reason_code="unsupported_area_unit",
            ledger={"calls": 0, "rule": "area", "value": "unsupported_area_unit"},
        )

    # Conservative residual validation of complete requested operation
    residual = _mask_spans(q, [*assign_spans, m.span()])
    residual_clean = _strip_benign_scope_clauses(residual)
    residual_clean = re.sub(r"\b(?:diện\s+tích|đơn\s+vị|area)\b", " ", residual_clean, flags=re.IGNORECASE)
    residual_clean = " ".join(residual_clean.split())
    if _RESIDUAL_OP_CUES_RE.search(residual_clean) or _AREA_IN_SCOPE_UNIT_RE.search(residual_clean):
        return None, CalcOutcome(
            topic="area",
            status="invalid",
            answer="Câu hỏi yêu cầu thêm phép toán hoặc chuyển đổi khác ngoài một phép đổi đơn vị diện tích đơn lẻ (m² ↔ cm²).",
            reason_code="unsupported_or_ambiguous_operation",
            ledger={"calls": 0, "rule": "area", "value": "unsupported_or_ambiguous_operation"},
        )

    if not raw_val:
        return None, CalcOutcome(
            topic="area",
            status="clarify",
            answer=f"Thiếu giá trị số cần đổi từ {src_canon} sang {dst_canon}.",
            reason_code="missing_value",
            ledger={"calls": 0, "rule": "area", "value": "clarify"},
        )

    bound_var_note: Dict[str, str] = {}
    if re.fullmatch(r"[A-Za-z](?:_?\d+)?", raw_val):
        if raw_val not in assignments:
            return None, CalcOutcome(
                topic="area",
                status="clarify",
                answer=f"Chưa thể đổi đơn vị vì biến «{raw_val}» chưa có giá trị số cụ thể.",
                reason_code="missing_variable",
                ledger={"calls": 0, "rule": "area", "value": "clarify", "missing": [raw_val]},
            )
        assigned_val, assigned_unit, _ = assignments[raw_val]
        if assigned_unit:
            a_canon, a_dim = _canonical_unit(assigned_unit)
            if a_dim != "area" or a_canon != src_canon:
                return None, CalcOutcome(
                    topic="area",
                    status="invalid",
                    answer=f"Đơn vị gán cho biến {raw_val} («{assigned_unit}») không khớp với đơn vị nguồn {src_canon}.",
                    reason_code="dimension_mismatch",
                    ledger={"calls": 0, "rule": "area", "value": "dimension_mismatch"},
                )
        n = assigned_val
        bound_var_note[raw_val] = _format_fraction(assigned_val)
    else:
        parsed_n = _parse_rational(raw_val)
        if parsed_n is None:
            return None, CalcOutcome(
                topic="area",
                status="invalid",
                answer="Giá trị diện tích cần đổi không hợp lệ.",
                reason_code="invalid_number",
                ledger={"calls": 0, "rule": "area", "value": "invalid"},
            )
        n = parsed_n

    if n < 0:
        return None, CalcOutcome(
            topic="area",
            status="invalid",
            answer="Diện tích không thể là số âm.",
            reason_code="negative_area",
            ledger={"calls": 0, "rule": "area", "value": "invalid"},
        )
    if src_canon == dst_canon:
        return None, CalcOutcome(
            topic="area",
            status="clarify",
            answer=f"Đơn vị nguồn và đơn vị đích đều là {src_canon}; hãy chọn đơn vị đích khác ({'cm²' if src_canon == 'm²' else 'm²'}) nếu muốn quy đổi.",
            reason_code="same_unit",
            ledger={"calls": 0, "rule": "area", "value": "clarify"},
        )

    return {
        "n": n,
        "src_canon": src_canon,
        "dst_canon": dst_canon,
        "bound_var_note": bound_var_note,
    }, None


def _solve_area(query: str, chunks: Sequence[Dict[str, Any]]) -> CalcOutcome:
    q = _nfc(query).strip()
    source_chunk = find_calc_source("area", chunks, query=q)
    if source_chunk is None:
        return CalcOutcome(
            topic="area",
            status="no_approved_rule",
            answer=NO_APPROVED_RULE_MESSAGE,
            reason_code="no_approved_rule",
            ledger={"calls": 0, "rule": "area", "value": "no_approved_rule"},
        )

    parsed, err = _parse_area_query(q)
    if err is not None or parsed is None:
        return err  # type: ignore[return-value]
    n: Fraction = parsed["n"]
    src_canon: str = parsed["src_canon"]
    dst_canon: str = parsed["dst_canon"]
    bound_var_note: Dict[str, str] = parsed["bound_var_note"]

    scale = Fraction(10000, 1) if src_canon == "m²" else Fraction(1, 10000)
    out = n * scale
    recomputed = _verify_area_arithmetic(n, scale, out)
    if not recomputed["verified"]:
        return CalcOutcome(
            topic="area",
            status="invalid",
            answer="Kiểm tra độc lập phép tính diện tích không nhất quán; từ chối xuất kết quả.",
            reason_code="verification_mismatch",
            ledger={"calls": 0, "rule": "area", "value": "verification_mismatch"},
        )
    n_fmt = _format_fraction(n)
    scale_fmt = "10000" if src_canon == "m²" else "1/10000"
    out_fmt = _format_fraction(out)
    var_prefix = f"Với {next(iter(bound_var_note))} = {n_fmt}: " if bound_var_note else ""
    ans = f"{var_prefix}{n_fmt} × {scale_fmt} = {out_fmt} {dst_canon} [S1]"
    conditions: Dict[str, Any] = {
        "dimension": "area",
        "non_negative": True,
        "source_unit": src_canon,
        "target_unit": dst_canon,
        "scale": scale_fmt,
    }
    if bound_var_note:
        conditions["variables_bound"] = bound_var_note
    return CalcOutcome(
        topic="area",
        status="answer",
        answer=ans,
        citation_chunk=source_chunk,
        rule_quote=source_chunk["rule_quote"],
        ledger={
            "calls": 0,
            "rule": "area",
            "value": out_fmt,
            "source_unit": src_canon,
            "target_unit": dst_canon,
            "conditions": conditions,
            "recomputed": recomputed,
        },
    )


# ---------------------------------------------------------------------------
# Topic 2: Sample mean
# ---------------------------------------------------------------------------

_MEAN_WEIGHTED_CUE_RE = re.compile(
    r"\b(?:trọng\s+số|weighted\s+(?:mean|average)|tần\s+số|weights?|frequencies)\b",
    re.IGNORECASE,
)

_MEAN_UNIT_RE = re.compile(
    r"^\s*(?P<num>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|[A-Za-z](?:_?\d+)?)\s*"
    r"(?P<unit>m²|cm²|km²|m³|cm³|kg|g|km|cm|mm|m|s|ms|phút|giờ|lít|%)?\s*$",
    re.IGNORECASE,
)

_MEAN_PRE_REMOVE_EXTREME_RE = re.compile(
    r"(?:(?:sau\s+khi|khi|nếu|rồi|after|when|if)\s+)?(?:(?:ta|we)\s+)?"
    r"(?P<op_prefix>loại(?:\s+(?:bỏ(?:\s+đi)?|trừ|ra|đi))?|bỏ(?:\s+(?:đi|ra|bớt))?|xóa(?:\s+(?:bỏ|đi))?|"
    r"ngoại\s+trừ|không\s+tính(?:\s+đến)?|trừ\s+(?:ra|đi)|remove|removing|drop|dropping|exclude|excluding|delete|omit|discard)\s+"
    r"(?:(?P<quant>một|1|tất\s+cả(?:\s+các)?|all|one)\s+)?(?:the\s+)?"
    r"(?:(?:giá\s+trị|phần\s+tử|con\s+số|số|điểm(?:\s+số)?|quan\s+sát|mục|values?|elements?|items?|scores?|numbers?|observations?)\s+)?"
    r"(?P<which>lớn\s+nhất|cao\s+nhất|cực\s+đại|maximum|largest|highest|max|nhỏ\s+nhất|thấp\s+nhất|cực\s+tiểu|minimum|smallest|lowest|min)"
    r"(?:\s+(?:ra\s+khỏi|khỏi|từ|của|trong|from|of|in)(?:\s+(?:the\s+)?(?:mẫu|dãy(?:\s+số)?|bộ\s+(?:số|dữ\s+liệu)|sample|data\s*set|nó|đó))?)?",
    re.IGNORECASE,
)

_MEAN_PRE_REPLACE_BY_VAL_RE = re.compile(
    r"(?:(?:sau\s+khi|nếu|rồi)?\s*)?(?:thay(?:\s+thế)?|sửa|đổi|replace)\s+"
    r"(?P<quant>tất\s+cả(?:\s+các)?\s+|all\s+)?(?:the\s+)?"
    r"(?:(?:giá\s+trị|phần\s+tử|số|quan\s+sát|value|observation|element|score|number)\s+)?"
    r"(?P<old>giá\s+trị\s+lớn\s+nhất|số\s+lớn\s+nhất|giá\s+trị\s+nhỏ\s+nhất|số\s+nhỏ\s+nhất|"
    rf"[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|{_VAR_TOKEN_STR})"
    rf"(?:\s*(?P<old_u>{_UNIT_SUFFIX_PAT}))?"
    r"\s+(?:bằng|thành|with|by)\s+"
    rf"(?P<new>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|{_VAR_TOKEN_STR})"
    rf"(?:\s*(?P<new_u>{_UNIT_SUFFIX_PAT}))?",
    re.IGNORECASE,
)

_MEAN_PRE_REPLACE_BY_POS_RE = re.compile(
    r"(?:(?:sau\s+khi|nếu|rồi)?\s*)?(?:thay(?:\s+thế)?|sửa|đổi|replace)\s+"
    r"(?:giá\s+trị|phần\s+tử|số|quan\s+sát|element|item|observation)\s+"
    r"(?:thứ\s+|ở\s+vị\s+trí\s+(?:thứ\s+)?|at\s+index\s+|#)(?P<idx>\d+|đầu\s+tiên|cuối\s+cùng)\s+"
    r"(?:bằng|thành|with|by)\s+"
    rf"(?P<new>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|{_VAR_TOKEN_STR})"
    rf"(?:\s*(?P<new_u>{_UNIT_SUFFIX_PAT}))?",
    re.IGNORECASE,
)

_MEAN_POST_MULTIPLY_RE = re.compile(
    r"(?:"
    r"(?:rồi|sau\s+đó|tiếp\s+theo|và|and\s+then|then)\s+(?:đem\s+)?(?:(?:nhân|multiply)"
    r"(?:\s+(?:kết\s+quả(?:\s+(?:này|đó|ấy))?|trung\s+bình(?:\s+(?:mẫu|cộng))?(?:\s+(?:này|đó|ấy))?|giá\s+trị\s+(?:này|đó|ấy)|nó|it|the\s+(?:sample\s+)?mean|the\s+result))?"
    rf"(?:\s+(?:với|cho|thêm|lên|by)\s+(?P<f1>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|{_VAR_TOKEN_STR})|\s+(?P<f1b>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?))|"
    rf"lấy\s+(?:kết\s+quả(?:\s+(?:này|đó|ấy))?|nó|giá\s+trị\s+(?:này|đó|ấy))\s+nhân(?:\s+(?:với|cho)\s+(?P<f1c>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|{_VAR_TOKEN_STR})|\s+(?P<f1d>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?))|"
    r"(?:nhân|gấp)\s+(?P<word_f2>đôi|ba)(?:\s+(?:kết\s+quả|nó))?)|"
    r"(?:(?:gấp|nhân)\s+(?P<word_f>đôi|ba)|gấp\s+(?P<f2>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?)\s+lần|(?P<f3>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?)\s+lần|nhân\s+(?P<f4>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?)\s+(?:với|lần))\s+(?:giá\s+trị\s+)?(?:trung\s+bình\s+(?:mẫu|cộng)|số\s+trung\s+bình|sample\s+mean|mean)|"
    r"(?:lấy\s+)?(?:giá\s+trị\s+)?(?:trung\s+bình\s+(?:mẫu|cộng)|số\s+trung\s+bình|sample\s+mean|mean)\s+"
    r"(?:của\s+(?:mẫu\s+|dãy(?:\s+số)?\s+|bộ\s+số\s+|các\s+số\s+)?(?:\s{2,})?)?"
    r"nhân(?:\s+(?:kết\s+quả(?:\s+(?:này|đó|ấy))?|nó))?"
    rf"(?:\s+(?:với|cho)\s+(?P<f5>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?|{_VAR_TOKEN_STR})|\s+(?P<f5b>[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?))|"
    r"double\s+(?:the\s+)?(?:sample\s+)?mean"
    r")",
    re.IGNORECASE,
)


def _split_sample_tokens(raw_list: str) -> Tuple[Optional[List[str]], Optional[str]]:
    """Split a sample list string carefully across `;`, `, `, `và`/`and`, preserving VN decimals."""
    text = _nfc(raw_list).strip()
    if not text:
        return [], None
    if ";" in text:
        text = re.sub(r"\s+(?:và|and)\s+", ";", text, flags=re.IGNORECASE)
        tokens = [t.strip() for t in text.split(";") if t.strip()]
        return tokens, None

    text_conj = re.sub(r"(?:\s*,\s*|\s+)(?:và|and)\s+", ", ", text, flags=re.IGNORECASE)
    if re.search(r",\s+", text_conj):
        tokens = [t.strip() for t in re.split(r",\s+", text_conj) if t.strip()]
        return tokens, None

    comma_count = text_conj.count(",")
    if comma_count == 0:
        if re.search(r"\s+", text_conj):
            tokens = [t.strip() for t in text_conj.split() if t.strip()]
            return tokens, None
        return [text_conj], None
    if "." in text_conj:
        return [t.strip() for t in text_conj.split(",") if t.strip()], None
    if comma_count == 1:
        return None, "Cách viết chứa dấu phẩy không có khoảng trắng (ví dụ `1,25`) chưa rõ là một số thập phân hay hai giá trị tách biệt; hãy dùng `;` để ngăn cách các phần tử."
    return [t.strip() for t in text_conj.split(",") if t.strip()], None


def _extract_sample_list_with_span(query: str) -> Tuple[Optional[str], Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Return (raw_list, full_matched_span, contrasted_example_span)."""
    q = _nfc(query).strip()
    contrast_actual = _is_example_vs_actual_sample_contrast(q)
    if contrast_actual is not None:
        m_act = re.search(r"(?:mẫu|dữ\s+liệu)\s+thực\s+tế\s*(?:là|:)?\s*\[([^\]]*)\]", q, re.I)
        m_ex = re.search(r"(?:ví\s+dụ[^.\n]*?\[[^\]]*\])", q, re.I)
        if m_act:
            return m_act.group(1), m_act.span(), (m_ex.span() if m_ex else None)

    bracketed = re.search(r"\[([^\]]*)\]", q)
    if bracketed:
        return bracketed.group(1), bracketed.span(), None

    # Stop boundary for trailing modifiers, variable assignments, page scopes, or question cues
    stop_la = (
        r"(?="
        r"(?:\s+và)?\s+(?:với|biết(?:\s+rằng)?|khi|trong\s+đó|giả\s+sử|where|given|with)\s+[A-Za-z](?:_?\d+)?\s*(?:=|bằng|là)"
        r"|\s*(?:,|;|\.|và|rồi|(?:sau\s+)?khi|nếu)?\s*(?:lấy\s+(?:kết\s+quả(?:\s+(?:này|đó|ấy))?|nó)\s+)?(?:loại(?:\s+(?:bỏ(?:\s+đi)?|trừ|ra|đi))?|bỏ(?:\s+(?:đi|ra|bớt))?|xóa(?:\s+(?:bỏ|đi))?|ngoại\s+trừ|không\s+tính(?:\s+đến)?|thay(?:\s+thế)?|sửa|nhân|chia|remove|removing|drop|dropping|exclude|excluding|delete|omit|discard|replace)\b"
        r"|\s+có\s+(?:số\s+|giá\s+trị\s+)?(?:trung\s+bình|sample\s+mean|arithmetic\s+(?:mean|average)|mean)"
        r"|\s+(?:ở|trong|tại|thuộc|theo|với|dựa\s+trên|dựa\s+vào)\s+(?:trang|tr\.|page|bài|chương|tài\s+liệu|sách)"
        r"|\s+(?:là\s+(?:bao\s+nhiêu|mấy)|bằng\s+(?:bao\s+nhiêu|mấy)|theo\s+|trong\s+|dựa\s+vào\s+|dựa\s+trên\s+)"
        r"|\s*(?:,\s*(?:rồi\s+)?(?:hãy\s+|hỏi\s+)?(?:tính|tìm|xác\s+định|cho\s+biết|hỏi|compute|calculate|find|evaluate)\b|"
        r",\s*(?:trung\s+bình\s+(?:mẫu|cộng)|số\s+trung\s+bình|giá\s+trị\s+trung\s+bình|sample\s+mean|arithmetic\s+mean)\b)"
        r"|\s*[.;:—-]\s*(?:hãy|hỏi|tính|tìm|xác\s+định|cho\s+biết|trung\s+bình|số\s+trung\s+bình|giá\s+trị\s+trung\s+bình|mean\b)"
        r"|[?!]|\.(?!\d)|$"
        r")"
    )

    # 1. Ordinary Vietnamese list BEFORE asking arithmetic mean (explicit noun introducer or bare list)
    lead_patterns = (
        rf"(?:(?:^|[.;?!]\s*)(?:hãy\s+|cho\s+|xét\s+|với\s+)?(?:(?:n\s*=\s*[+-]?\d+(?:[.,]\d+)?(?:\s+(?:phần\s+tử|giá\s+trị|số|quan\s+sát))?\s*(?:và|,|:)\s*)|(?:(?:hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)\s+))?(?:các\s+|những\s+)?(?:số|giá\s+trị|phần\s+tử|điểm(?:\s+số)?|mẫu|dãy(?:\s+số)?)\s+(?:gồm\s+|có\s+|là\s+|:\s*)?(?:(?:n\s*=\s*)?[+-]?\d+(?:[.,]\d+)?\s+(?:phần\s+tử|giá\s+trị|số|quan\s+sát|elements?|values?|items?|scores?)\s*(?:gồm|có|là|:)\s*)?)"
        rf"(?P<list>.+?){stop_la}",
        rf"(?:(?:^|[.;?!]\s*)(?:cho\s+)?)"
        rf"(?P<list>(?:[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?|{_VAR_TOKEN_STR})(?:\s*(?:m²|cm²|km²|m³|cm³|kg|g|km|cm|mm|m|s|ms|phút|giờ|lít|%))?"
        rf"(?:\s*(?:;|,\s*|\s+(?:và|and)\s+)\s*(?:[+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?|{_VAR_TOKEN_STR})(?:\s*(?:m²|cm²|km²|m³|cm³|kg|g|km|cm|mm|m|s|ms|phút|giờ|lít|%))?)+)"
        rf"(?=\s+(?:có\s+(?:số\s+|giá\s+trị\s+)?(?:trung\s+bình|sample\s+mean|mean)|(?:nếu|khi|sau\s+khi)\s+(?:loại|bỏ|xóa|thay)|\s*[.;:,—-]\s*(?:hãy|hỏi|tính|tìm|trung\s+bình|mean)))",
    )
    for pat in lead_patterns:
        for m in re.finditer(pat, q, re.IGNORECASE):
            candidate = m.group("list").strip()
            # Ensure list is actually followed by a mean question/cue later in the query
            tail = q[m.end() :]
            if not re.search(r"(?:trung\s+bình|mean|average)", tail, re.I):
                continue
            if re.fullmatch(r"(?:mẫu|dãy\s+số|bộ\s+số|các\s+số|số\s+liệu)?\s*(?:này|đó|trên|trong\s+tài\s+liệu|đã\s+cho)", candidate, re.I):
                continue
            # Avoid stealing an assignment block like "x = 5"
            if "=" in candidate:
                continue
            return candidate, m.span("list"), None

    # 2. List AFTER mean or collection keyword
    trailing_patterns = (
        rf"(?:mẫu\s+(?:gồm|có|là|:)|dãy\s+(?:số|giá\s+trị)\s+(?:gồm|có|là|:)?|bộ\s+(?:số|dữ\s+liệu)\s+(?:gồm|có|là|:)?|các\s+(?:số|giá\s+trị)\s+(?:gồm|có|là|:)?)\s*(?:(?:n\s*=\s*)?\d+(?:[.,]\d+)?\s+(?:phần\s+tử|giá\s+trị|số|quan\s+sát|elements?|values?|items?|scores?)\s*(?:gồm|có|là|:)\s*)?(?P<list>(?:[^\n?!]|\.(?=\d))+?){stop_la}",
        rf"(?:trung\s+bình\s+(?:mẫu|cộng)|giá\s+trị\s+trung\s+bình|số\s+trung\s+bình|sample\s+mean|arithmetic\s+(?:mean|average)|mean)"
        rf"(?:\s*\([^)]*\))?\s+(?:của|cho|of|dựa\s+trên|dựa\s+vào)\s+(?:mẫu\s+|dãy\s+số\s+|các\s+số\s+|các\s+giá\s+trị\s+|bộ\s+số\s+|data\s+set\s+|scores\s+)?(?P<list>(?:[^\n?!]|\.(?=\d))+?){stop_la}",
    )
    for pat in trailing_patterns:
        m = re.search(pat, q, re.IGNORECASE)
        if m:
            candidate = m.group("list").strip()
            if re.fullmatch(r"(?:mẫu|dãy\s+số|bộ\s+số|các\s+số|số\s+liệu)?\s*(?:này|đó|trên|trong\s+tài\s+liệu|đã\s+cho)", candidate, re.I):
                return None, None, None
            if "=" in candidate:
                continue
            return candidate, m.span("list"), None
    return None, None, None


def _extract_sample_list_text(query: str) -> Optional[str]:
    raw_list, _, _ = _extract_sample_list_with_span(query)
    return raw_list


def _verify_mean_arithmetic(
    effective_values: Sequence[Fraction],
    mean_val: Fraction,
    final_val: Fraction,
    post_factor: Optional[Fraction],
) -> Dict[str, Any]:
    n = len(effective_values)
    total_indep = Fraction(0)
    for v in effective_values:
        total_indep += v
    indep_mean = total_indep / n
    deviation_sum = sum((v - indep_mean for v in effective_values), Fraction(0))
    sum_invariant = (indep_mean * n == total_indep) and (deviation_sum == Fraction(0))
    indep_final = indep_mean * post_factor if post_factor is not None else indep_mean
    verified = (indep_mean == mean_val) and (indep_final == final_val) and sum_invariant
    return {
        "method": "exact_fraction_sum_and_zero_deviation_invariant",
        "mean": _format_fraction(indep_mean),
        "value": _format_fraction(indep_final),
        "verified": verified,
        "invariants": {
            "n_positive": n > 0,
            "mean_times_n_equals_sum": indep_mean * n == total_indep,
            "zero_sum_deviations": deviation_sum == 0,
        },
    }


def _resolve_mean_operand(
    raw_tok: str,
    raw_unit: Optional[str],
    assignments: Mapping[str, Tuple[Fraction, Optional[str], str]],
    unit_canon: Optional[str],
    bound_vars: Dict[str, str],
    role_label: str,
) -> Tuple[Optional[Fraction], Optional[CalcOutcome]]:
    """Resolve a numeric literal or assigned variable for mean pre/post operations."""
    eff_unit = raw_unit
    if re.fullmatch(r"[A-Za-z](?:_?\d+)?", raw_tok):
        if raw_tok not in assignments:
            return None, CalcOutcome(
                topic="mean",
                status="clarify",
                answer=f"Chưa rõ giá trị số của biến {role_label} «{raw_tok}».",
                reason_code="missing_variables",
                ledger={"calls": 0, "rule": "mean", "value": "clarify", "missing": [raw_tok]},
            )
        val, a_unit, _ = assignments[raw_tok]
        eff_unit = eff_unit or a_unit
        bound_vars[raw_tok] = _format_fraction(val)
    else:
        parsed = _parse_rational(raw_tok)
        if parsed is None:
            return None, CalcOutcome(
                topic="mean",
                status="invalid",
                answer=f"Giá trị {role_label} «{raw_tok}» không hợp lệ.",
                reason_code="invalid_sample_value",
                ledger={"calls": 0, "rule": "mean", "value": "invalid"},
            )
        val = parsed
    if (unit_canon and eff_unit and unit_canon.lower() != eff_unit.lower()) or (not unit_canon and eff_unit):
        return None, CalcOutcome(
            topic="mean",
            status="invalid",
            answer=f"Đơn vị giá trị {role_label} không đồng nhất với mẫu.",
            reason_code="dimension_mismatch",
            ledger={"calls": 0, "rule": "mean", "value": "dimension_mismatch"},
        )
    return val, None


_MEAN_INVALID_QUERY_SCOPE_PAT = re.compile(
    r"(?:"
    r"(?:population\s+mean|trung\s+bình\s+(?:cả\s+)?(?:quần|tổng)\s+thể)|"
    r"(?:chứng\s+minh|suy\s+(?:ra|luận)|khẳng\s+định|kết\s+luận)\s+(?:được\s+)?(?:quan\s+hệ\s+)?nhân\s+quả|"
    r"proves?\s+causation|"
    r"đại\s+diện\s+(?:cho\s+)?(?:cả\s+|toàn\s+bộ\s+)?(?:quần|tổng)\s+thể|"
    r"represents?\s+the\s+(?:entire|whole)\s+population"
    r")",
    re.IGNORECASE,
)

_NON_REAL_SAMPLE_RE = re.compile(
    r"^(?:nan|[+-]?inf(?:inity)?|[+-]?∞|"
    r"[+-]?\d+(?:[.,]\d+)?\s*[+-]\s*(?:\d+(?:[.,]\d+)?)?[ij]|"
    r"[+-]?\d+(?:[.,]\d+)?[ij])$",
    re.IGNORECASE,
)


def _has_invalid_mean_query_scope(q: str) -> bool:
    """Return True if query misapplies sample mean to population mean, causation, or full-population inference."""
    for m in _MEAN_INVALID_QUERY_SCOPE_PAT.finditer(q):
        tok = m.group(0).casefold()
        if "population mean" in tok or "quần thể" in tok and "đại diện" not in tok and "population" not in tok:
            return True
        if "trung bình" in tok:
            return True
        prefix = q[max(0, m.start() - 35) : m.start()].casefold()
        if not re.search(r"\b(?:không|chưa|chẳng|not|never|nor|neither|without)\b", prefix):
            return True
    return False


_SAMPLE_N_NUM_PAT = r"(?P<num>[+-−–]?\s*(?:\d+(?:[.,]\d+)?(?:\s*/\s*[+-−–]?\s*\d+(?:[.,]\d+)?)?|[.,]\d+))"
_SAMPLE_N_UNIT_PAT = (
    rf"(?:[ \t]*(?P<unit>{_UNIT_SUFFIX_PAT})"
    rf"(?=(?:[ \t]*(?:[,;.)\]<>=≤≥!?]|$|\bvà\b|\band\b|\bthì\b|\bcho\b|\btính\b|\btìm\b|\bnhưng\b|\bnhân\b))(?![ \t]*=|\.[A-Za-zÀ-ỹ])))?"
)
_SAMPLE_N_NUM_END = rf"{_SAMPLE_N_NUM_PAT}{_SAMPLE_N_UNIT_PAT}(?!\.\d|,\d|[A-Za-zÀ-ỹ0-9_])"

_SAMPLE_N_FWD_RE = re.compile(
    rf"(?<![A-Za-zÀ-ỹ0-9_])n\s*(?P<op><=|≤|>=|≥|<|>|=|\bbằng\b|\blà\b|"
    rf"\bnhỏ\s+hơn(?:\s+hoặc\s+bằng)?\b|\bbé\s+hơn(?:\s+hoặc\s+bằng)?\b|"
    rf"\blớn\s+hơn(?:\s+hoặc\s+bằng)?\b|\bkhông\s+(?:lớn|vượt)\s+quá\b|\bkhông\s+(?:nhỏ|bé)\s+hơn\b|"
    rf"\btối\s+đa(?:\s+(?:là|bằng))?\b|\btối\s+thiểu(?:\s+(?:là|bằng))?\b|\bít\s+nhất(?:\s+(?:là|bằng))?\b)\s*{_SAMPLE_N_NUM_END}",
    re.IGNORECASE,
)
_SAMPLE_N_REV_RE = re.compile(
    rf"(?:(?<=^)|(?<=[\s,;:(])){_SAMPLE_N_NUM_END}\s*(?P<op><=|≤|>=|≥|<|>|(?<![<>≤≥!])=)\s*n(?![A-Za-zÀ-ỹ0-9_])",
    re.IGNORECASE,
)
_SAMPLE_N_COUNT_PATTERNS: Tuple[Tuple[re.Pattern[str], bool], ...] = (
    (re.compile(rf"mẫu\s+(?:gồm|có)\s+{_SAMPLE_N_NUM_END}\s+(?:giá\s+trị|số|phần\s+tử)\b", re.IGNORECASE), False),
    (re.compile(rf"(?:^|[.;?!]\s*)(?P<core>(?:cho\s+|xét\s+|với\s+)?{_SAMPLE_N_NUM_END}\s+(?:giá\s+trị|số|phần\s+tử)\b)", re.IGNORECASE), True),
)

_REV_OP_FLIP: Dict[str, str] = {"<": ">", "<=": ">=", "≤": ">=", ">": "<", ">=": "<=", "≥": "<=", "=": "="}


def _canon_n_operator(raw_op: str) -> str:
    op = " ".join(_nfc(raw_op).casefold().split())
    if op in {"<=", "≤"} or "nhỏ hơn hoặc bằng" in op or "bé hơn hoặc bằng" in op or "không lớn quá" in op or "không vượt quá" in op or op.startswith("tối đa"):
        return "<="
    if op == "<" or op in {"nhỏ hơn", "bé hơn"}:
        return "<"
    if op in {">=", "≥"} or "lớn hơn hoặc bằng" in op or "không nhỏ hơn" in op or "không bé hơn" in op or op.startswith("tối thiểu") or op.startswith("ít nhất"):
        return ">="
    if op == ">" or op == "lớn hơn":
        return ">"
    return "="


def _fraction_floor_ceil(val: Fraction) -> Tuple[int, int]:
    floor_v = val.numerator // val.denominator
    ceil_v = -((-val.numerator) // val.denominator)
    return floor_v, ceil_v


def _parse_n_bound_token(raw_num: str, unit: Optional[str]) -> Tuple[Optional[Fraction], Optional[CalcOutcome]]:
    """Validate and parse a single numeric token for sample count `n`."""
    if unit:
        return None, CalcOutcome(
            topic="mean",
            status="invalid",
            answer=f"Số lượng phần tử n không thể mang đơn vị thứ nguyên «{unit}».",
            reason_code="dimension_mismatch",
            ledger={"calls": 0, "rule": "mean", "value": "dimension_mismatch"},
        )
    parsed = _parse_rational(re.sub(r"\s+", "", raw_num))
    if parsed is None:
        return None, CalcOutcome(
            topic="mean",
            status="invalid",
            answer=f"Số lượng phần tử nêu ra ({raw_num.strip()}) không hợp lệ; quy tắc trung bình mẫu yêu cầu số nguyên dương n > 0.",
            reason_code="invalid_sample_size",
            ledger={"calls": 0, "rule": "mean", "value": "invalid"},
        )
    return parsed, None


def _analyze_sample_size_constraints(
    text: str,
    *,
    allow_n_symbol: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[CalcOutcome]]:
    """Parse and validate explicit `n` bounds/counts against positive integers using exact arithmetic."""
    constraints: List[Tuple[str, Fraction, str, Tuple[int, int], bool]] = []
    if allow_n_symbol:
        for m in _SAMPLE_N_FWD_RE.finditer(text):
            parsed, err = _parse_n_bound_token(m.group("num"), m.group("unit"))
            if err is not None or parsed is None:
                return None, err
            op = _canon_n_operator(m.group("op"))
            constraints.append((op, parsed, m.group(0).strip(), m.span(), op == "="))

        for m in _SAMPLE_N_REV_RE.finditer(text):
            if re.search(r"=\s*$", text[max(0, m.start() - 4) : m.start()]):
                continue
            parsed, err = _parse_n_bound_token(m.group("num"), m.group("unit"))
            if err is not None or parsed is None:
                return None, err
            op = _REV_OP_FLIP.get(m.group("op"), "=")
            constraints.append((op, parsed, m.group(0).strip(), m.span(), op == "="))

    for pat, use_core in _SAMPLE_N_COUNT_PATTERNS:
        for m in pat.finditer(text):
            parsed, err = _parse_n_bound_token(m.group("num"), m.group("unit"))
            if err is not None or parsed is None:
                return None, err
            span = m.span("core") if use_core else m.span()
            constraints.append(("=", parsed, m.group("num").strip(), span, True))

    user_min_int: Optional[int] = None
    user_max_int: Optional[int] = None
    declared_n: Optional[int] = None
    bound_labels: List[str] = []
    spans: List[Tuple[int, int]] = []

    for op, val, label, span, is_exact_decl in constraints:
        spans.append(span)
        floor_v, ceil_v = _fraction_floor_ceil(val)
        if op == "=":
            if val.denominator != 1 or val <= 0:
                return None, CalcOutcome(
                    topic="mean",
                    status="invalid",
                    answer=f"Số lượng phần tử nêu ra (n = {_format_conflict_value(val)}) không hợp lệ; quy tắc trung bình mẫu yêu cầu số nguyên dương n > 0.",
                    reason_code="invalid_sample_size",
                    ledger={"calls": 0, "rule": "mean", "value": "invalid"},
                )
            int_val = val.numerator
            user_min_int = int_val if user_min_int is None else max(user_min_int, int_val)
            user_max_int = int_val if user_max_int is None else min(user_max_int, int_val)
            if is_exact_decl and declared_n is None:
                declared_n = int_val
        elif op == ">=":
            user_min_int = ceil_v if user_min_int is None else max(user_min_int, ceil_v)
            bound_labels.append(label)
        elif op == ">":
            lo = floor_v + 1
            user_min_int = lo if user_min_int is None else max(user_min_int, lo)
            bound_labels.append(label)
        elif op == "<=":
            user_max_int = floor_v if user_max_int is None else min(user_max_int, floor_v)
            bound_labels.append(label)
        elif op == "<":
            hi = ceil_v - 1
            user_max_int = hi if user_max_int is None else min(user_max_int, hi)
            bound_labels.append(label)

    if user_max_int is not None and user_max_int < 1:
        return None, CalcOutcome(
            topic="mean",
            status="invalid",
            answer="Điều kiện n không hợp lệ: trung bình mẫu yêu cầu số lượng phần tử là số nguyên dương n > 0.",
            reason_code="invalid_sample_size",
            ledger={"calls": 0, "rule": "mean", "value": "invalid"},
        )
    if user_min_int is not None and user_max_int is not None and user_min_int > user_max_int:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer=f"Các điều kiện số lượng phần tử n mâu thuẫn nhau ({', '.join(dict.fromkeys(bound_labels)) or 'n'}).",
            reason_code="conflicting_parameters",
            ledger={"calls": 0, "rule": "mean", "value": "conflicting_parameters"},
        )

    eff_min = max(1, user_min_int) if user_min_int is not None else 1
    return {
        "min_int": eff_min,
        "max_int": user_max_int,
        "declared_n": declared_n,
        "bound_labels": bound_labels,
        "spans": spans,
    }, None


def _check_explicit_sample_size_invalid(
    text: str,
    *,
    allow_n_symbol: bool = True,
) -> Optional[CalcOutcome]:
    """Reject explicit sample sizes violating positive-integer `n > 0`."""
    _, err = _analyze_sample_size_constraints(text, allow_n_symbol=allow_n_symbol)
    return err


def _parse_mean_query(q: str) -> Tuple[Optional[Dict[str, Any]], Optional[CalcOutcome]]:
    """Parse and validate a sample-mean query independently of rule lookup."""
    if _MEAN_COMPOUND_OTHER_STATS_RE.search(q):
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi yêu cầu thêm đại lượng thống kê khác (như trung vị, yếu vị, phương sai hoặc độ lệch chuẩn) ngoài quy tắc trung bình mẫu đơn lẻ.",
            reason_code="compound_statistic_unsupported",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )

    if _has_invalid_mean_query_scope(q):
        return None, CalcOutcome(
            topic="mean",
            status="invalid",
            answer="Quy tắc đã xác minh chỉ định nghĩa trung bình mẫu (mô tả dữ liệu khi n > 0), không áp dụng cho trung bình quần thể hay suy luận nhân quả/đại diện toàn quần thể.",
            reason_code="invalid_scope",
            ledger={"calls": 0, "rule": "mean", "value": "invalid"},
        )

    if len(re.findall(r"\[[^\]]*\]", q)) > 1 and _is_example_vs_actual_sample_contrast(q) is None:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi chứa nhiều mẫu dữ liệu riêng biệt; hãy hỏi từng mẫu riêng để tính trung bình mẫu.",
            reason_code="multiple_samples",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )

    if _MEAN_WEIGHTED_CUE_RE.search(q):
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi yêu cầu tính trung bình có trọng số/tần số, nhưng thiếu bộ trọng số đầy đủ tương ứng hoặc định nghĩa trong đoạn nguồn đang xét chỉ nêu trung bình cộng không trọng số.",
            reason_code="missing_or_unsupported_weights",
            ledger={"calls": 0, "rule": "mean", "value": "clarify", "missing": ["trọng số"]},
        )

    if re.search(r"\b(?:giả\s+sử|giả\s+định)\b[^.?!\n]{0,80}(?:chưa\s+biết|thiếu|ẩn|không\s+rõ)", q, re.I):
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi chỉ nêu giả định còn thiếu dữ kiện số cụ thể của mẫu, chưa thể tính trung bình mẫu.",
            reason_code="incomplete_assumption",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )

    raw_list, list_span, example_span = _extract_sample_list_with_span(q)
    if raw_list is None:
        n_err = _check_explicit_sample_size_invalid(q, allow_n_symbol=True)
        if n_err is not None:
            return None, n_err
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Chưa thấy bộ giá trị số cụ thể của mẫu trong câu hỏi (không tự lấy số từ ví dụ trong tài liệu); vui lòng cung cấp đầy đủ các giá trị cần tính.",
            reason_code="missing_sample_values",
            ledger={"calls": 0, "rule": "mean", "value": "clarify", "missing": ["các giá trị của mẫu"]},
        )
    if not raw_list.strip():
        q_outside_empty = _mask_spans(q, [s for s in (list_span, example_span) if s is not None])
        n_err = _check_explicit_sample_size_invalid(q_outside_empty, allow_n_symbol=True)
        if n_err is not None:
            return None, n_err
        return None, CalcOutcome(
            topic="mean",
            status="undefined",
            answer="Mẫu rỗng: n = 0, không thể chia tổng cho n.",
            reason_code="empty_sample",
            ledger={"calls": 0, "rule": "mean", "value": "undefined"},
        )

    tokens, sep_err = _split_sample_tokens(raw_list)
    if sep_err:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer=sep_err,
            reason_code="ambiguous_separator",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )
    if not tokens:
        return None, CalcOutcome(
            topic="mean",
            status="undefined",
            answer="Mẫu rỗng: n = 0, không thể chia tổng cho n.",
            reason_code="empty_sample",
            ledger={"calls": 0, "rule": "mean", "value": "undefined"},
        )

    # Identify variable tokens present inside the list before deciding if `n = k` is sample count
    list_symbol_names = {
        um.group("num").strip().casefold()
        for tok in tokens
        for um in [_MEAN_UNIT_RE.fullmatch(tok)]
        if um and re.fullmatch(r"[A-Za-z](?:_?\d+)?", um.group("num").strip())
    }
    reserved_vars = set()
    if "n" not in list_symbol_names:
        reserved_vars.add("n")

    q_outside_list = _mask_spans(q, [s for s in (list_span, example_span) if s is not None])
    n_constraints, n_err_outside = _analyze_sample_size_constraints(
        q_outside_list,
        allow_n_symbol=("n" not in list_symbol_names),
    )
    if n_err_outside is not None or n_constraints is None:
        return None, n_err_outside

    assignments, assign_spans, assign_conflicts, _ = _extract_variable_assignments(
        q_outside_list,
        reserved_names=reserved_vars,
    )
    if assign_conflicts:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer=f"Giá trị biến được gán mâu thuẫn nhau: {', '.join(assign_conflicts)}.",
            reason_code="conflicting_parameters",
            ledger={"calls": 0, "rule": "mean", "value": "conflicting_parameters"},
        )

    declared_n: Optional[int] = n_constraints["declared_n"]
    n_min_int: int = n_constraints["min_int"]
    n_max_int: Optional[int] = n_constraints["max_int"]
    n_bound_labels: List[str] = n_constraints["bound_labels"]
    n_constraint_spans: List[Tuple[int, int]] = n_constraints["spans"]

    values: List[Fraction] = []
    units: List[Optional[str]] = []
    variables: List[str] = []
    bound_vars: Dict[str, str] = {}
    for tok in tokens:
        if tok in {"...", "…"}:
            variables.append("…")
            continue
        if _NON_REAL_SAMPLE_RE.fullmatch(tok):
            return None, CalcOutcome(
                topic="mean",
                status="invalid",
                answer=f"Phần tử «{tok}» không phải số thực; quy tắc trung bình mẫu chỉ áp dụng cho n số thực.",
                reason_code="non_real_sample_value",
                ledger={"calls": 0, "rule": "mean", "value": "invalid"},
            )
        um = _MEAN_UNIT_RE.fullmatch(tok)
        if not um:
            return None, CalcOutcome(
                topic="mean",
                status="clarify",
                answer=f"Không thể phân tích phần tử «{tok}» trong mẫu số liệu; hãy cung cấp các giá trị số hợp lệ.",
                reason_code="unparsed_sample_item",
                ledger={"calls": 0, "rule": "mean", "value": "clarify"},
            )
        num_tok = um.group("num").strip()
        unit_tok = um.group("unit").strip() if um.group("unit") else None
        if re.fullmatch(r"[A-Za-z](?:_?\d+)?", num_tok):
            if num_tok in assignments:
                a_val, a_unit, _ = assignments[num_tok]
                if unit_tok and a_unit and unit_tok.lower() != a_unit.lower():
                    return None, CalcOutcome(
                        topic="mean",
                        status="invalid",
                        answer=f"Đơn vị gán cho biến {num_tok} («{a_unit}») không khớp đơn vị «{unit_tok}» trong mẫu.",
                        reason_code="dimension_mismatch",
                        ledger={"calls": 0, "rule": "mean", "value": "dimension_mismatch"},
                    )
                values.append(a_val)
                units.append(unit_tok or a_unit)
                bound_vars[num_tok] = _format_fraction(a_val) + (f" {a_unit}" if a_unit else "")
            else:
                if num_tok not in variables:
                    variables.append(num_tok)
            continue
        parsed = _parse_rational(num_tok)
        if parsed is None:
            return None, CalcOutcome(
                topic="mean",
                status="invalid",
                answer=f"Giá trị «{num_tok}» trong mẫu không hợp lệ.",
                reason_code="invalid_sample_value",
                ledger={"calls": 0, "rule": "mean", "value": "invalid"},
            )
        values.append(parsed)
        units.append(unit_tok)

    if variables:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer=f"Chưa thể tính trung bình mẫu vì còn biến/phần tử chưa có giá trị số cụ thể: {', '.join(variables)}.",
            reason_code="missing_variables",
            ledger={"calls": 0, "rule": "mean", "value": "clarify", "missing": variables},
        )

    non_null_units = {u.lower() for u in units if u}
    if len(non_null_units) > 1 or (non_null_units and any(u is None for u in units)):
        return None, CalcOutcome(
            topic="mean",
            status="invalid",
            answer="Các giá trị trong mẫu có đơn vị hoặc thứ nguyên không đồng nhất; cần quy về cùng một đơn vị trước khi tính trung bình mẫu.",
            reason_code="dimension_mismatch",
            ledger={"calls": 0, "rule": "mean", "value": "dimension_mismatch"},
        )

    if declared_n is not None and declared_n != len(values):
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer=f"Số lượng phần tử nêu ra (n = {declared_n}) mâu thuẫn với {len(values)} giá trị được cung cấp; cần bổ sung giá trị còn thiếu hoặc chỉnh lại n.",
            reason_code="count_mismatch",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )
    if len(values) < n_min_int or (n_max_int is not None and len(values) > n_max_int):
        cond_desc = ", ".join(dict.fromkeys(n_bound_labels)) or f"[{n_min_int}, {n_max_int}]"
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer=f"Điều kiện số lượng phần tử ({cond_desc}) mâu thuẫn với {len(values)} giá trị được cung cấp; cần chỉnh lại mẫu hoặc điều kiện n.",
            reason_code="count_mismatch",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )

    # Parse explicit pre-aggregation and post-aggregation operations outside sample/assignments
    op_spans: List[Tuple[int, int]] = []
    q_ops = _mask_spans(
        q,
        [s for s in (list_span, example_span, *n_constraint_spans, *assign_spans) if s is not None],
    )

    pre_op_desc: Optional[str] = None
    pre_op_kind: Optional[str] = None
    effective_values = list(values)
    unit_canon = next((u for u in units if u), None)

    rem_matches = list(_MEAN_PRE_REMOVE_EXTREME_RE.finditer(q_ops))
    rep_val_matches = list(_MEAN_PRE_REPLACE_BY_VAL_RE.finditer(q_ops))
    rep_pos_matches = list(_MEAN_PRE_REPLACE_BY_POS_RE.finditer(q_ops))
    post_mul_matches = list(_MEAN_POST_MULTIPLY_RE.finditer(q_ops))

    if len(rem_matches) + len(rep_val_matches) + len(rep_pos_matches) > 1:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi kết hợp nhiều phép biến đổi mẫu trước khi tính trung bình; cần thực hiện từng bước rõ ràng.",
            reason_code="unsupported_or_ambiguous_operation",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )
    if len(post_mul_matches) > 1:
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi yêu cầu nhiều phép biến đổi nối tiếp sau khi tính trung bình; chưa hỗ trợ tự động chuỗi phép toán này.",
            reason_code="unsupported_or_ambiguous_operation",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )

    if rem_matches:
        rm = rem_matches[0]
        op_spans.append(rm.span())
        which_raw = rm.group("which").casefold()
        is_max = any(k in which_raw for k in ("lớn", "cao", "cực đại", "max", "largest", "highest"))
        quant = (rm.group("quant") or "").casefold()
        drop_all = any(k in quant for k in ("tất cả", "all"))
        drop_one = any(k in quant for k in ("một", "1", "one"))
        if len(effective_values) <= 1:
            return None, CalcOutcome(
                topic="mean",
                status="undefined",
                answer="Sau khi loại bỏ phần tử cực trị, mẫu còn 0 giá trị (n = 0); không thể chia tổng cho n.",
                reason_code="empty_sample_after_operation",
                ledger={"calls": 0, "rule": "mean", "value": "undefined"},
            )
        target_ext = max(effective_values) if is_max else min(effective_values)
        occ = sum(1 for v in effective_values if v == target_ext)
        if occ > 1 and not drop_all and not drop_one:
            return None, CalcOutcome(
                topic="mean",
                status="clarify",
                answer=f"Giá trị {'lớn nhất' if is_max else 'nhỏ nhất'} ({_format_fraction(target_ext)}) xuất hiện {occ} lần trong mẫu; vui lòng nêu rõ bỏ một giá trị hay bỏ tất cả.",
                reason_code="ambiguous_sample_operation",
                ledger={"calls": 0, "rule": "mean", "value": "clarify"},
            )
        if drop_all:
            remaining = [v for v in effective_values if v != target_ext]
            if not remaining:
                return None, CalcOutcome(
                    topic="mean",
                    status="undefined",
                    answer="Sau khi bỏ tất cả giá trị cực trị, mẫu rỗng (n = 0).",
                    reason_code="empty_sample_after_operation",
                    ledger={"calls": 0, "rule": "mean", "value": "undefined"},
                )
            effective_values = remaining
            pre_op_kind = "remove_all_max" if is_max else "remove_all_min"
        else:
            idx_rm = effective_values.index(target_ext)
            effective_values.pop(idx_rm)
            pre_op_kind = "remove_max" if is_max else "remove_min"
        pre_op_desc = f"Loại bỏ giá trị {'lớn nhất' if is_max else 'nhỏ nhất'} ({_format_fraction(target_ext)})"

    elif rep_pos_matches:
        rp = rep_pos_matches[0]
        op_spans.append(rp.span())
        idx_raw = rp.group("idx").strip().casefold()
        if idx_raw == "đầu tiên":
            pos = 1
        elif idx_raw == "cuối cùng":
            pos = len(effective_values)
        else:
            pos = int(idx_raw)
        if pos < 1 or pos > len(effective_values):
            return None, CalcOutcome(
                topic="mean",
                status="invalid",
                answer=f"Vị trí phần tử thứ {pos} nằm ngoài phạm vi mẫu có {len(effective_values)} giá trị.",
                reason_code="index_out_of_range",
                ledger={"calls": 0, "rule": "mean", "value": "invalid"},
            )
        new_raw = rp.group("new").strip()
        new_u = rp.group("new_u").strip() if rp.group("new_u") else None
        new_val, err_out = _resolve_mean_operand(new_raw, new_u, assignments, unit_canon, bound_vars, "thay thế")
        if err_out is not None or new_val is None:
            return None, err_out
        old_val = effective_values[pos - 1]
        effective_values[pos - 1] = new_val
        pre_op_kind = "replace_at_index"
        pre_op_desc = f"Thay phần tử thứ {pos} ({_format_fraction(old_val)}) bằng {_format_fraction(new_val)}"

    elif rep_val_matches:
        rv = rep_val_matches[0]
        op_spans.append(rv.span())
        quant = (rv.group("quant") or "").casefold()
        replace_all = any(k in quant for k in ("tất cả", "all"))
        old_raw = rv.group("old").strip()
        old_u = rv.group("old_u").strip() if rv.group("old_u") else None
        new_raw = rv.group("new").strip()
        new_u = rv.group("new_u").strip() if rv.group("new_u") else None

        if re.search(r"lớn\s+nhất", old_raw, re.I):
            old_val = max(effective_values)
        elif re.search(r"nhỏ\s+nhất", old_raw, re.I):
            old_val = min(effective_values)
        else:
            resolved_old, err_out = _resolve_mean_operand(old_raw, old_u, assignments, unit_canon, bound_vars, "cần thay")
            if err_out is not None or resolved_old is None:
                return None, err_out
            old_val = resolved_old

        new_val, err_out = _resolve_mean_operand(new_raw, new_u, assignments, unit_canon, bound_vars, "thay thế")
        if err_out is not None or new_val is None:
            return None, err_out

        occ = sum(1 for v in effective_values if v == old_val)
        if occ == 0:
            return None, CalcOutcome(
                topic="mean",
                status="invalid",
                answer=f"Không tìm thấy giá trị {_format_fraction(old_val)} trong mẫu để thay thế.",
                reason_code="replacement_target_not_found",
                ledger={"calls": 0, "rule": "mean", "value": "invalid"},
            )
        if occ > 1 and not replace_all:
            return None, CalcOutcome(
                topic="mean",
                status="clarify",
                answer=f"Giá trị {_format_fraction(old_val)} xuất hiện {occ} lần trong mẫu; vui lòng nêu rõ thay một vị trí cụ thể hay thay tất cả.",
                reason_code="ambiguous_sample_operation",
                ledger={"calls": 0, "rule": "mean", "value": "clarify"},
            )
        effective_values = [new_val if v == old_val else v for v in effective_values]
        pre_op_kind = "replace_observation"
        pre_op_desc = f"Thay giá trị {_format_fraction(old_val)} bằng {_format_fraction(new_val)}"

    post_factor: Optional[Fraction] = None
    if post_mul_matches:
        pm = post_mul_matches[0]
        op_spans.append(pm.span())
        word_f = (pm.group("word_f") or pm.group("word_f2") or "").casefold()
        if word_f == "đôi" or "double" in pm.group(0).casefold():
            post_factor = Fraction(2)
        elif word_f == "ba":
            post_factor = Fraction(3)
        else:
            raw_f = (
                pm.group("f1")
                or pm.group("f1b")
                or pm.group("f1c")
                or pm.group("f1d")
                or pm.group("f2")
                or pm.group("f3")
                or pm.group("f4")
                or pm.group("f5")
                or pm.group("f5b")
                or ""
            ).strip()
            if re.fullmatch(r"[A-Za-z](?:_?\d+)?", raw_f):
                if raw_f not in assignments:
                    return None, CalcOutcome(
                        topic="mean",
                        status="clarify",
                        answer=f"Chưa rõ giá trị số của hệ số nhân «{raw_f}».",
                        reason_code="missing_variables",
                        ledger={"calls": 0, "rule": "mean", "value": "clarify", "missing": [raw_f]},
                    )
                post_factor, f_unit, _ = assignments[raw_f]
                if f_unit:
                    return None, CalcOutcome(
                        topic="mean",
                        status="invalid",
                        answer=f"Hệ số nhân «{raw_f}» không thể mang đơn vị thứ nguyên «{f_unit}».",
                        reason_code="dimension_mismatch",
                        ledger={"calls": 0, "rule": "mean", "value": "dimension_mismatch"},
                    )
                bound_vars[raw_f] = _format_fraction(post_factor)
            else:
                post_factor = _parse_rational(raw_f)
                if post_factor is None:
                    return None, CalcOutcome(
                        topic="mean",
                        status="invalid",
                        answer=f"Hệ số nhân «{raw_f}» không hợp lệ.",
                        reason_code="invalid_sample_value",
                        ledger={"calls": 0, "rule": "mean", "value": "invalid"},
                    )

    # Conservative residual validation of complete requested operation
    residual = _mask_spans(
        q,
        [s for s in (list_span, example_span, *n_constraint_spans, *assign_spans, *op_spans) if s is not None],
    )
    if pre_op_kind is not None:
        residual = re.sub(
            r"(?:,\s*)?\b(?:rồi|sau\s+đó|tiếp\s+theo|then)\b(?=\s+(?:(?:hãy\s+)?(?:tính|tìm|xác\s+định|cho\s+biết|compute|calculate|find|evaluate)\s+)?(?:(?:the\s+)?(?:số|giá\s+trị)\s+)?(?:trung\s+bình|sample\s+mean|mean)\b)",
            " ",
            residual,
            flags=re.IGNORECASE,
        )
    residual_clean = re.sub(
        r"\b(?:(?:số|giá\s+trị)\s+)?(?:trung\s+bình\s+(?:mẫu|cộng)|sample\s+mean|arithmetic\s+(?:mean|average)|mean)\b",
        " ",
        residual,
        flags=re.IGNORECASE,
    )
    residual_clean = re.sub(
        r"\b(?:mẫu(?:\s+gồm|\s+có|\s+là)?|dãy(?:\s+số)?(?:\s+gồm|\s+có|\s+là)?|bộ\s+(?:số|dữ\s+liệu)|các\s+(?:số|giá\s+trị)|những\s+(?:số|giá\s+trị)|(?:hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s+(?:số|giá\s+trị|phần\s+tử)|dựa\s+(?:trên|vào)|phần\s+tử|scores?|data\s*set|values?)\b",
        " ",
        residual_clean,
        flags=re.IGNORECASE,
    )
    residual_clean = _strip_benign_scope_clauses(residual_clean)
    if _RESIDUAL_OP_CUES_RE.search(residual_clean):
        return None, CalcOutcome(
            topic="mean",
            status="clarify",
            answer="Câu hỏi có yêu cầu hoặc phép biến đổi bổ sung chưa được hỗ trợ đầy đủ ngoài quy tắc trung bình mẫu xác minh được.",
            reason_code="unsupported_or_ambiguous_operation",
            ledger={"calls": 0, "rule": "mean", "value": "clarify"},
        )

    return {
        "values": values,
        "effective_values": effective_values,
        "unit_canon": unit_canon,
        "bound_vars": bound_vars,
        "pre_op_desc": pre_op_desc,
        "pre_op_kind": pre_op_kind,
        "post_factor": post_factor,
    }, None


def _solve_mean(query: str, chunks: Sequence[Dict[str, Any]]) -> CalcOutcome:
    q = _nfc(query).strip()
    source_chunk = find_calc_source("mean", chunks, query=q)
    if source_chunk is None:
        return CalcOutcome(
            topic="mean",
            status="no_approved_rule",
            answer=NO_APPROVED_RULE_MESSAGE,
            reason_code="no_approved_rule",
            ledger={"calls": 0, "rule": "mean", "value": "no_approved_rule"},
        )

    parsed, err = _parse_mean_query(q)
    if err is not None or parsed is None:
        return err  # type: ignore[return-value]
    values: List[Fraction] = parsed["values"]
    effective_values: List[Fraction] = parsed["effective_values"]
    unit_canon: Optional[str] = parsed["unit_canon"]
    bound_vars: Dict[str, str] = parsed["bound_vars"]
    pre_op_desc: Optional[str] = parsed["pre_op_desc"]
    pre_op_kind: Optional[str] = parsed["pre_op_kind"]
    post_factor: Optional[Fraction] = parsed["post_factor"]

    total = sum(effective_values, Fraction(0))
    mean_val = total / len(effective_values)
    final_val = mean_val * post_factor if post_factor is not None else mean_val

    recomputed = _verify_mean_arithmetic(effective_values, mean_val, final_val, post_factor)
    if not recomputed["verified"]:
        return CalcOutcome(
            topic="mean",
            status="invalid",
            answer="Kiểm tra độc lập phép tính trung bình mẫu không nhất quán; từ chối xuất kết quả.",
            reason_code="verification_mismatch",
            ledger={"calls": 0, "rule": "mean", "value": "verification_mismatch"},
        )

    total_fmt = _format_fraction(total)
    mean_fmt = _format_fraction(mean_val)
    final_fmt = _format_fraction(final_val)
    unit_suffix = f" {unit_canon}" if unit_canon else ""

    parts: List[str] = []
    if bound_vars:
        parts.append("Thay biến " + ", ".join(f"{k} = {v}" for k, v in bound_vars.items()) + ".")
    if pre_op_desc:
        eff_str = ", ".join(_format_fraction(v) for v in effective_values)
        parts.append(f"{pre_op_desc}, mẫu còn [{eff_str}].")
    parts.append(f"Tổng {total_fmt} chia {len(effective_values)} giá trị bằng {mean_fmt}{unit_suffix}. [S1]")
    if post_factor is not None:
        parts.append(f"Nhân với {_format_fraction(post_factor)} được {final_fmt}{unit_suffix}.")
    ans = " ".join(parts)

    conditions: Dict[str, Any] = {
        "n_original": len(values),
        "n_effective": len(effective_values),
        "uniform_unit": unit_canon,
    }
    if bound_vars:
        conditions["variables_bound"] = bound_vars
    if pre_op_kind:
        conditions["pre_operation"] = pre_op_kind
        conditions["original_values"] = [_format_fraction(v) for v in values]
        conditions["effective_values"] = [_format_fraction(v) for v in effective_values]
    if post_factor is not None:
        conditions["post_operation"] = "multiply_mean"
        conditions["post_factor"] = _format_fraction(post_factor)

    return CalcOutcome(
        topic="mean",
        status="answer",
        answer=ans,
        citation_chunk=source_chunk,
        rule_quote=source_chunk["rule_quote"],
        ledger={
            "calls": 0,
            "rule": "mean",
            "value": final_fmt,
            "mean_value": mean_fmt,
            "n": len(effective_values),
            "conditions": conditions,
            "recomputed": recomputed,
        },
    )


# ---------------------------------------------------------------------------
# Topic 3: Discrete Shannon entropy
# ---------------------------------------------------------------------------

_ENTROPY_BAD_UNIT_RE = re.compile(
    r"(?:\bhartleys?\b|\bbans?\b|\bdits?\b|\bdecits?\b|\bnepits?\b|\bbytes?\b|\btrits?\b|"
    r"\bk?cal/K\b|\bk?J/(?:mol[·*])?K\b|\berg/K\b|\beV/K\b|\bk_B\b|\bBoltzmann\b|\bClausius\b|"
    r"cơ\s+số\s+(?!2\b|hai\b|e\b)[A-Za-z0-9_]+\b|base\s+(?!2\b|two\b|e\b)[A-Za-z0-9_]+\b|"
    r"\blog_?(?:10|3|4|8|b)\b|common\s+log(?:arithm)?|"
    r"entropy\s+vi\s+phân|differential\s+entropy|entropy\s+liên\s+tục|continuous\s+entropy|"
    r"entropy\s+nhiệt\s+động|thermodynamic\s+entropy|"
    r"cross[-\s]?entropy|entropy\s+chéo|relative\s+entropy|entropy\s+tương\s+đối|kullback[-\s]leibler|\bkl\b|"
    r"conditional\s+entropy|entropy\s+có\s+điều\s+kiện|joint\s+entropy|entropy\s+(?:đồng\s+thời|kết\s+hợp)|"
    r"mutual\s+information|thông\s+tin\s+tương\s+hỗ|r[eé]nyi|tsallis|"
    r"H\s*\(\s*[A-Za-z]\s*\|\s*[A-Za-z]\s*\)|H\s*\(\s*[A-Za-z]\s*,\s*[A-Za-z]\s*\)|"
    r"chưa\s+chuẩn\s+hóa|không\s+chuẩn\s+hóa|unnormalized|mật\s+độ\s+xác\s+suất|"
    r"không\s+(?:dùng|áp\s+dụng)\s+quy\s+ước\s+0\s*(?:log|ln))",
    re.IGNORECASE,
)

_ENTROPY_PROSE_DIST_WORDS_RE = re.compile(
    r"\b(?:đều|trạng\s+thái|kết\s+quả|đồng\s+xu|xúc\s+xắc|biến\s+ngẫu\s+nhiên|biến|outcomes?|uniform|fair)\b",
    re.IGNORECASE,
)


def _verify_entropy_arithmetic(probs: Sequence[Fraction], h_dec: Decimal, unit: str) -> Dict[str, Any]:
    float_terms = [float(v) for v in probs if v > 0]
    if unit == "nat":
        indep_f = -math.fsum(t * math.log(t) for t in float_terms)
        max_bound = math.log(len(probs)) if probs else 0.0
    else:
        indep_f = -math.fsum(t * math.log2(t) for t in float_terms)
        max_bound = math.log2(len(probs)) if probs else 0.0
    h_f = float(h_dec)
    diff = abs(h_f - indep_f)
    in_bounds = (-1e-12 <= h_f <= max_bound + 1e-12)
    prob_sum_one = (sum(probs, Fraction(0)) == Fraction(1))
    all_in_0_1 = all(Fraction(0) <= v <= Fraction(1) for v in probs)
    verified = bool(diff < 1e-9 and in_bounds and prob_sum_one and all_in_0_1)
    return {
        "method": f"math_log_{'e' if unit == 'nat' else '2'}_fsum_and_max_entropy_bound",
        "value": _format_decimal_clean(Decimal(str(indep_f)), sig_digits=6),
        "verified": verified,
        "invariants": {
            "sum_equals_1": prob_sum_one,
            "all_probs_in_0_1": all_in_0_1,
            "within_0_to_log_k": in_bounds,
        },
    }


def _parse_entropy_query(
    q: str,
    *,
    supports_bits: Optional[bool] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[CalcOutcome]]:
    """Parse and validate a Shannon entropy query independently of rule lookup."""
    if _ENTROPY_BAD_UNIT_RE.search(q):
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Quy tắc trong tài liệu chỉ áp dụng cho entropy Shannon rời rạc; không áp dụng cho đơn vị/cơ số ngoài nguồn hoặc entropy vi phân, có điều kiện, đồng thời, hoặc entropy chéo.",
            reason_code="dimension_or_domain_mismatch",
            ledger={"calls": 0, "rule": "entropy", "value": "dimension_mismatch"},
        )

    req_unit = _entropy_requested_unit(q)
    if req_unit == "both":
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Câu hỏi yêu cầu đồng thời cả đơn vị bit và nat; vui lòng chỉ định một đơn vị đo duy nhất.",
            reason_code="dimension_or_domain_mismatch",
            ledger={"calls": 0, "rule": "entropy", "value": "dimension_mismatch"},
        )
    if supports_bits is not None and req_unit == "bit" and not supports_bits:
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Quy tắc nguồn chỉ nêu entropy theo đơn vị nat (ln), chưa có căn cứ nguồn cho đơn vị bit (log₂).",
            reason_code="dimension_or_domain_mismatch",
            ledger={"calls": 0, "rule": "entropy", "value": "dimension_mismatch"},
        )

    all_brackets = list(re.finditer(r"\[([^\]]*)\]", q))
    if len(all_brackets) > 1:
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Quy tắc trong tài liệu chỉ tính entropy Shannon của một phân phối xác suất rời rạc đơn lẻ, không áp dụng cho nhiều phân phối cùng lúc.",
            reason_code="dimension_or_domain_mismatch",
            ledger={"calls": 0, "rule": "entropy", "value": "multiple_distributions"},
        )

    raw_list: Optional[str] = None
    list_span: Optional[Tuple[int, int]] = None
    if all_brackets:
        raw_list = all_brackets[0].group(1)
        list_span = all_brackets[0].span()
    else:
        stop_ent = (
            r"(?="
            r"(?:\s+và)?\s+(?:với|biết(?:\s+rằng)?|khi|trong\s+đó|giả\s+sử|where|given|with)\s+[A-Za-z](?:_?\d+)?\s*(?:=|bằng|là)"
            r"|\s+có\s+(?:entropy|(?:hàm\s+)?lượng\s+(?:thông\s+)?tin|độ\s+bất\s+định)"
            r"|\s+(?:tính|tìm|xác\s+định|(?:theo|bằng|dùng)\s+(?:đơn\s+vị\s+)?(?:bits?|nats?|cơ\s+số\s+(?:2|hai|e)|base\s+(?:2|two|e)|ln|log_?2|log₂|log_?e)|bằng\s+(?:bao\s+nhiêu|mấy)|là\s+(?:bao\s+nhiêu|mấy))"
            r"|\.(?!\d)\s*(?:tính|tìm|hãy)"
            r"|[?!]|\.(?!\d)|$"
            r")"
        )
        m_list = re.search(
            rf"(?:phân\s+phối(?:\s+xác\s+suất)?|các\s+xác\s+suất|xác\s+suất(?:\s+(?:gồm|là))?|p\s*=)\s*(?:của\s+)?(?P<list>(?:[^\n?!]|\.(?=\d))+?){stop_ent}",
            q,
            re.IGNORECASE,
        )
        if not m_list:
            m_list = re.search(
                r"(?:^|[.;?!]\s*)(?:cho\s+)?"
                rf"(?P<list>(?:[+-]?\d+(?:[.,]\d+)?(?:\s*(?:%|/\s*\d+))?|{_VAR_TOKEN_STR})"
                rf"(?:\s*(?:;|,\s*|\s+(?:và|and)\s+)\s*(?:[+-]?\d+(?:[.,]\d+)?(?:\s*(?:%|/\s*\d+))?|{_VAR_TOKEN_STR}))+)"
                r"(?=\s+có\s+(?:entropy|(?:hàm\s+)?lượng\s+(?:thông\s+)?tin|độ\s+bất\s+định))",
                q,
                re.IGNORECASE,
            )
        if m_list:
            cand = m_list.group("list").strip()
            if _ENTROPY_PROSE_DIST_WORDS_RE.search(cand) and not re.search(r"(?:0[.,]\d|\d+\s*/\s*\d+|\d+\s*%|[;,])", cand):
                raw_list = None
            elif "=" not in cand:
                raw_list = cand
                list_span = m_list.span("list")

    if raw_list is None:
        return None, CalcOutcome(
            topic="entropy",
            status="clarify",
            answer=f"Cần cung cấp đầy đủ phân phối xác suất rời rạc (các giá trị p_i trong [0, 1] có tổng bằng 1) để tính entropy Shannon theo {req_unit}.",
            reason_code="missing_distribution",
            ledger={"calls": 0, "rule": "entropy", "value": "clarify"},
        )
    if not raw_list.strip():
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Phân phối rỗng: không hợp lệ vì tổng xác suất khác 1.",
            reason_code="empty_distribution",
            ledger={"calls": 0, "rule": "entropy", "value": "invalid"},
        )

    tokens, sep_err = _split_sample_tokens(raw_list)
    if sep_err:
        return None, CalcOutcome(
            topic="entropy",
            status="clarify",
            answer=sep_err,
            reason_code="ambiguous_separator",
            ledger={"calls": 0, "rule": "entropy", "value": "clarify"},
        )

    q_outside = _mask_spans(q, [list_span] if list_span else [])
    assignments, assign_spans, assign_conflicts, _ = _extract_variable_assignments(
        q_outside,
        allow_percent=True,
    )
    if assign_conflicts:
        return None, CalcOutcome(
            topic="entropy",
            status="clarify",
            answer=f"Giá trị xác suất gán cho biến mâu thuẫn nhau: {', '.join(assign_conflicts)}.",
            reason_code="conflicting_parameters",
            ledger={"calls": 0, "rule": "entropy", "value": "conflicting_parameters"},
        )

    declared_k_match = re.search(r"(\d+)\s+(?:kết\s+quả|trạng\s+thái|giá\s+trị|biến\s+cố)", q_outside, re.I)
    declared_k = int(declared_k_match.group(1)) if declared_k_match else None
    declared_k_span = declared_k_match.span() if declared_k_match else None

    probs: List[Fraction] = []
    variables: List[str] = []
    bound_vars: Dict[str, str] = {}
    for tok in tokens or ():
        if re.fullmatch(r"[A-Za-z](?:_?\d+)?", tok):
            if tok in assignments:
                a_val, a_unit, _ = assignments[tok]
                if a_unit and a_unit != "%":
                    return None, CalcOutcome(
                        topic="entropy",
                        status="invalid",
                        answer=f"Biến xác suất «{tok}» không thể mang đơn vị thứ nguyên «{a_unit}».",
                        reason_code="dimension_or_domain_mismatch",
                        ledger={"calls": 0, "rule": "entropy", "value": "dimension_mismatch"},
                    )
                probs.append(a_val)
                bound_vars[tok] = _format_fraction(a_val)
            else:
                variables.append(tok)
            continue
        p = _parse_rational(tok, allow_percent=True)
        if p is None:
            return None, CalcOutcome(
                topic="entropy",
                status="invalid",
                answer=f"Giá trị xác suất «{tok}» không hợp lệ.",
                reason_code="invalid_probability",
                ledger={"calls": 0, "rule": "entropy", "value": "invalid"},
            )
        probs.append(p)

    if variables:
        return None, CalcOutcome(
            topic="entropy",
            status="clarify",
            answer=f"Chưa thể tính entropy Shannon vì còn xác suất dạng biến chưa có giá trị cụ thể: {', '.join(variables)}.",
            reason_code="missing_variables",
            ledger={"calls": 0, "rule": "entropy", "value": "clarify", "missing": variables},
        )

    if declared_k is not None and declared_k != len(probs):
        return None, CalcOutcome(
            topic="entropy",
            status="clarify",
            answer=f"Số kết quả nêu ra ({declared_k}) mâu thuẫn với {len(probs)} giá trị xác suất được cung cấp.",
            reason_code="count_mismatch",
            ledger={"calls": 0, "rule": "entropy", "value": "clarify"},
        )

    # Conservative residual validation of complete requested operation
    residual = _mask_spans(
        q,
        [s for s in (list_span, declared_k_span, *assign_spans) if s is not None],
    )
    residual_clean = re.sub(
        r"\b(?:entropy(?:\s+shannon)?|shannon(?:\s+entropy)?|(?:hàm\s+)?lượng\s+(?:thông\s+)?tin(?:\s+riêng)?\s+trung\s+bình|độ\s+bất\s+định\s+trung\s+bình|"
        r"(?:theo|bằng|dùng|với|in|using)\s+(?:đơn\s+vị\s+)?(?:bits?|nats?)|đơn\s+vị\s+(?:bits?|nats?)|bits?|nats?|"
        r"(?:theo\s+|dùng\s+|bằng\s+)?(?:cơ\s+số\s+(?:2|hai|e)|base\s+(?:2|two|e)|log_?2|log₂|log_?e|logₑ|ln|natural\s+log(?:arithm)?|l[oô]garit\s+tự\s+nhiên|logarithm\s+tự\s+nhiên)|"
        r"phân\s+phối(?:\s+xác\s+suất)?|xác\s+suất(?:\s+(?:gồm|là))?|rời\s+rạc|discrete|probability|distribution)\b",
        " ",
        residual,
        flags=re.IGNORECASE,
    )
    residual_clean = _strip_benign_scope_clauses(residual_clean)
    if _RESIDUAL_OP_CUES_RE.search(residual_clean):
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Câu hỏi có phép toán hoặc điều kiện bổ sung ngoài quy tắc tính entropy Shannon rời rạc đơn lẻ.",
            reason_code="unsupported_or_ambiguous_operation",
            ledger={"calls": 0, "rule": "entropy", "value": "unsupported_or_ambiguous_operation"},
        )

    if not probs or any(not (Fraction(0) <= v <= Fraction(1)) for v in probs) or sum(probs) != Fraction(1):
        return None, CalcOutcome(
            topic="entropy",
            status="invalid",
            answer=f"Phân phối không hợp lệ: cần mọi xác suất trong [0, 1] và tổng bằng 1 (tổng hiện tại là {_format_fraction(sum(probs, Fraction(0)))}).",
            reason_code="invalid_distribution",
            ledger={"calls": 0, "rule": "entropy", "value": "invalid"},
        )

    return {
        "probs": probs,
        "req_unit": req_unit,
        "bound_vars": bound_vars,
    }, None


def _solve_entropy(query: str, chunks: Sequence[Dict[str, Any]]) -> Optional[CalcOutcome]:
    q = _nfc(query).strip()
    source_chunk = find_calc_source("entropy", chunks, query=q)
    if source_chunk is None:
        return CalcOutcome(
            topic="entropy",
            status="no_approved_rule",
            answer=NO_APPROVED_RULE_MESSAGE,
            reason_code="no_approved_rule",
            ledger={"calls": 0, "rule": "entropy", "value": "no_approved_rule"},
        )

    rule_meta = source_chunk.get("_rule_meta") or {}
    parsed, err = _parse_entropy_query(q, supports_bits=bool(rule_meta.get("supports_bits", False)))
    if err is not None or parsed is None:
        return err
    probs: List[Fraction] = parsed["probs"]
    req_unit: str = parsed["req_unit"]
    bound_vars: Dict[str, str] = parsed["bound_vars"]

    has_zero_prob = any(v == 0 for v in probs)
    zero_supported = bool(rule_meta.get("zero_convention_supported", False))
    if has_zero_prob and not zero_supported:
        return CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Đoạn nguồn được xác minh không nêu quy ước 0 log(0) = 0 (hoặc yêu cầu p_i > 0), nên chưa đủ căn cứ nguồn để tính cho phân phối chứa xác suất 0.",
            reason_code="unsupported_zero_condition",
            ledger={"calls": 0, "rule": "entropy", "value": "unsupported_zero_condition"},
        )

    # A valid discrete entropy request in nats against a log2-only source delegates to normal RAG fallback
    if req_unit == "nat" and not rule_meta.get("supports_nats", False):
        return None

    with localcontext() as ctx:
        ctx.prec = 50
        terms = [Decimal(v.numerator) / Decimal(v.denominator) for v in probs if v > 0]
        if req_unit == "nat":
            h = -sum((t * t.ln() for t in terms), Decimal(0))
        else:
            ln2 = Decimal(2).ln()
            h = -sum((t * t.ln() for t in terms), Decimal(0)) / ln2
        h_str = _format_decimal_clean(h, sig_digits=6)

    recomputed = _verify_entropy_arithmetic(probs, h, req_unit)
    if not recomputed["verified"]:
        return CalcOutcome(
            topic="entropy",
            status="invalid",
            answer="Kiểm tra độc lập phép tính entropy không nhất quán; từ chối xuất kết quả.",
            reason_code="verification_mismatch",
            ledger={"calls": 0, "rule": "entropy", "value": "verification_mismatch"},
        )

    var_prefix = ("Với " + ", ".join(f"{k} = {v}" for k, v in bound_vars.items()) + ": ") if bound_vars else ""
    if req_unit == "nat":
        if zero_supported and has_zero_prob:
            ans = f"{var_prefix}H = −Σ p ln(p) = {h_str} nat, theo quy ước 0 ln(0) = 0 trong nguồn. [S1]"
        else:
            ans = f"{var_prefix}H = −Σ p ln(p) = {h_str} nat. [S1]"
    else:
        if zero_supported and has_zero_prob:
            ans = f"{var_prefix}H = −Σ p log₂(p) = {h_str} bit, theo quy ước 0 log₂(0) = 0 trong nguồn. [S1]"
        else:
            ans = f"{var_prefix}H = −Σ p log₂(p) = {h_str} bit. [S1]"

    conditions: Dict[str, Any] = {
        "discrete_distribution": True,
        "unit": req_unit,
        "base": "e" if req_unit == "nat" else "2",
        "k": len(probs),
        "zero_probability_present": has_zero_prob,
        "zero_convention_supported": zero_supported,
    }
    if bound_vars:
        conditions["variables_bound"] = bound_vars

    return CalcOutcome(
        topic="entropy",
        status="answer",
        answer=ans,
        citation_chunk=source_chunk,
        rule_quote=source_chunk["rule_quote"],
        ledger={
            "calls": 0,
            "rule": "entropy",
            "value": h_str,
            "unit": req_unit,
            "conditions": conditions,
            "recomputed": recomputed,
        },
    )


# ---------------------------------------------------------------------------
# Topic 4: Bayes taxi
# ---------------------------------------------------------------------------

_TAXI_BLUE_ALIASES = r"(?:Blue|xanh\s+nước\s+biển|xanh\s+dương|xanh\s+da\s+trời)"
_TAXI_GREEN_ALIASES = r"(?:Green|xanh\s+lá\s+cây|xanh\s+lá|xanh\s+lục)"
_TAXI_COLOR_NC = rf"(?:{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})"
_TAXI_COLOR = rf"(?P<c>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})"
_TAXI_COLOR_R = rf"(?P<r>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})"
_TAXI_NUMBER = r"(?P<n>[+-]?\d+(?:[.,]\d+)?\s*(?:%|phần\s+trăm|percent|/\s*\d+)|[+-]?0(?:[.,]\d+)?(?=\s|[.,;?!)]|$)|[+-]?1(?:[.,]0+)?(?=\s*(?:[.,;?!)]|$)))"

_TAXI_COND_LEAD = r"(?:khi|nếu|với|đối\s+với|cho|when|if|for)"
_TAXI_SUBJECT_COLOR_NC = rf"(?:(?:chiếc\s+)?(?:xe|taxi|cab)\s+)?(?:thật(?:\s+sự)?\s+(?:là|có\s+màu)\s+|thực\s+sự\s+(?:là|có\s+màu)\s+|là\s+|có\s+màu\s+|màu\s+|is\s+)?{_TAXI_COLOR_NC}"
_TAXI_SUBJECT_COLOR = rf"(?:(?:chiếc\s+)?(?:xe|taxi|cab)\s+)?(?:thật(?:\s+sự)?\s+(?:là|có\s+màu)\s+|thực\s+sự\s+(?:là|có\s+màu)\s+|là\s+|có\s+màu\s+|màu\s+|is\s+)?{_TAXI_COLOR}"

_TAXI_FLEET_PAIR_RE = re.compile(
    rf"(?:cứ|trong(?:\s+số)?|mỗi)\s+(?P<tot>\d+)\s+(?:chiếc\s+)?(?:xe\s+)?(?:taxi|cabs?)\s*(?:thì\s+)?có\s+"
    rf"(?P<n1>\d+(?:[.,]\d+)?)\s+(?:chiếc\s+|xe\s+)?(?:taxi\s+)?(?:màu\s+|hãng\s+)?{_TAXI_COLOR}\s*"
    rf"(?:,|và|còn)\s*(?:có\s+)?(?P<n2>\d+(?:[.,]\d+)?)\s+(?:chiếc\s+|xe\s+)?(?:taxi\s+)?(?:màu\s+|hãng\s+)?(?P<c2>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})",
    re.IGNORECASE,
)

_TAXI_FLEET_SINGLE_RE = re.compile(
    rf"(?:(?:cứ|trong(?:\s+số)?|mỗi)\s+(?P<tot>\d+)\s+(?:chiếc\s+)?(?:xe\s+)?(?:taxi|cabs?)\s*(?:thì\s+)?có\s+(?P<n>\d+(?:[.,]\d+)?)\s+(?:chiếc\s+|xe\s+)?(?:taxi\s+)?(?:màu\s+|hãng\s+)?{_TAXI_COLOR}|"
    rf"(?P<n_front>\d+(?:[.,]\d+)?)\s*(?:trên|trong(?:\s+số)?|out\s+of)\s*(?P<tot_front>\d+)\s+(?:chiếc\s+)?(?:xe\s+)?(?:taxi|cabs?)\s*(?:là|có\s+màu|thuộc(?:\s+hãng)?|màu|are)?\s*{_TAXI_COLOR_R})",
    re.IGNORECASE,
)

_TAXI_RATIO_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "ratio",
        re.compile(
            rf"(?:tỷ\s+lệ|ratio(?:\s+of)?)\s+(?:số\s+)?(?:xe\s+|hãng\s+|taxi\s+)?{_TAXI_COLOR}\s*(?::|/|so\s+với|với|và|to)\s*(?:số\s+)?(?:xe\s+|hãng\s+|taxi\s+)?(?P<c2>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})\s*(?:là|bằng|=|:|is)?\s*(?P<a1>\d+(?:[.,]\d+)?)\s*(?::|/|trên|to)\s*(?P<a2>\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "ratio",
        re.compile(
            rf"(?:xe\s+|hãng\s+|taxi\s+)?{_TAXI_COLOR}\s*:\s*(?:xe\s+|hãng\s+|taxi\s+)?(?P<c2>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})\s*=\s*(?P<a1>\d+(?:[.,]\d+)?)\s*:\s*(?P<a2>\d+(?:[.,]\d+)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "ratio",
        re.compile(
            rf"(?:tỷ\s+lệ|ratio)\s+(?P<a1>\d+(?:[.,]\d+)?)\s*:\s*(?P<a2>\d+(?:[.,]\d+)?)\s+(?:giữa\s+|của\s+|cho\s+)?(?:xe\s+|hãng\s+)?{_TAXI_COLOR}\s+(?:và|với|so\s+với|to)\s+(?:xe\s+|hãng\s+)?(?P<c2>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})",
            re.IGNORECASE,
        ),
    ),
    (
        "mul",
        re.compile(
            rf"(?:số\s+)?(?:xe\s+|hãng\s+|taxi\s+)?{_TAXI_COLOR}\s+(?:nhiều\s+)?gấp\s+(?P<mul>\d+(?:[.,]\d+)?)\s+lần\s+(?:số\s+)?(?:xe\s+|hãng\s+|taxi\s+)?(?P<c2>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})",
            re.IGNORECASE,
        ),
    ),
)

_TAXI_PATTERNS: Tuple[Tuple[str, str], ...] = (
    # 1. Explicit symmetric reliability (shared or per-witness)
    ("sym_correct", rf"(?:(?:mỗi\s+(?:nhân\s+chứng|người)|cả\s+(?:hai|ba|\d+)(?:\s+nhân\s+chứng)?|họ)\s+(?:đều\s+)?)?(?:(?:phân\s+biệt|nhận(?:\s+diện)?|xác\s+định|nhân\s+chứng|nói|báo)\s+)*(?:chính\s+xác|đúng)\s+(?:cả\s+hai|từng|mỗi)\s+màu(?:\s+một)?(?:\s+(?:trong|với\s+xác\s+suất))?\s*{_TAXI_NUMBER}"),
    ("sym_correct", rf"(?:(?:phân\s+biệt|nhận(?:\s+diện)?|xác\s+định|nhân\s+chứng(?:\s+độc\s+lập)?|mỗi\s+(?:nhân\s+chứng|người)|cả\s+(?:hai|ba|\d+)(?:\s+nhân\s+chứng)?|họ|nói|báo)\s+)*(?:đều\s+|vẫn\s+)?(?:chính\s+xác|đúng)\s+(?:(?:ở(?:\s+mức)?|mức|tại|đạt|trong|với\s+xác\s+suất)\s+)?{_TAXI_NUMBER}\s+(?:cho\s+|đối\s+với\s+|ở\s+|với\s+)?(?:cả\s+hai|từng|mỗi)\s+màu(?:\s+một)?"),
    ("sym_correct", rf"(?:độ\s+(?:chính\s+xác|tin\s+cậy)|tỷ\s+lệ\s+(?:nhận\s+diện\s+|báo\s+)?đúng|xác\s+suất\s+(?:nhận(?:\s+diện)?\s+)?đúng)\s+(?:của\s+)?(?:(?:mỗi|các|từng|cả\s+hai)\s+)?(?:nhân\s+chứng\s+)?(?:cho|đối\s+với|với)\s+(?:cả\s+hai|từng|mỗi)\s+màu(?:\s+một)?\s*(?:là|bằng|thành|ở(?:\s+mức)?|mức|tại|đạt|=|:)?\s*{_TAXI_NUMBER}"),
    ("sym_correct", rf"(?:(?:(?:vẫn\s+)?giữ(?:\s+nguyên)?\s+)?(?:độ\s+(?:chính\s+xác|tin\s+cậy)|tỷ\s+lệ\s+(?:nhận\s+diện\s+|báo\s+)?đúng|xác\s+suất\s+(?:nhận(?:\s+diện)?\s+)?đúng)\s+(?:của\s+)?(?:(?:mỗi|các|từng|cả\s+hai)\s+)?(?:nhân\s+chứng\s+)?(?:(?:vẫn\s+|giữ(?:\s+nguyên)?\s+)*(?:ở(?:\s+mức)?|mức|tại|đạt|với\s+mức|là|bằng|thành|=|:)\s+)?{_TAXI_NUMBER}\s*(?:cho|đối\s+với|với|trên|ở)\s+(?:cả\s+hai|từng|mỗi)\s+màu(?:\s+một)?)"),
    ("sym_correct", rf"(?:witness\s+(?:accuracy|reliability)|accurate)\s+(?:stays?\s+at|is|at|of|=|:)?\s*{_TAXI_NUMBER}\s+(?:for|on)\s+(?:both|each)\s+colou?rs?"),
    ("sym_correct_unqualified", rf"(?:độ\s+(?:chính\s+xác|tin\s+cậy)|tỷ\s+lệ\s+(?:nhận\s+diện\s+|báo\s+)?đúng)\s+(?:của\s+)?(?:(?:mỗi|các|từng|cả\s+hai)\s+)?(?:nhân\s+chứng\s+)?(?:là|bằng|thành|ở(?:\s+mức)?|mức|tại|đạt|=|:)?\s*{_TAXI_NUMBER}"),
    ("sym_correct_unqualified", rf"(?:mỗi\s+|các\s+|cả\s+hai\s+)?nhân\s+chứng\s+(?:đều\s+)?(?:(?:nhận(?:\s+diện)?|phân\s+biệt|nói|báo)\s+)?(?:chính\s+xác|đúng)(?:\s+màu)?(?:\s+(?:trong|với\s+xác\s+suất))?\s*{_TAXI_NUMBER}"),
    ("sym_error", rf"(?:nhận(?:\s+diện)?|báo|khai|nói|(?:và|nhưng|còn)\s+(?:nhận(?:\s+diện)?\s+)?)\s*(?:sai|nhầm)\s+(?:cho|ở|với)\s+(?:cả\s+hai|từng|mỗi)\s+màu(?:\s+(?:trong|với\s+xác\s+suất))?\s+{_TAXI_NUMBER}"),
    ("sym_error_unqualified", rf"(?:nhận(?:\s+diện)?|báo|khai|nói|(?:và|nhưng|còn)\s+(?:nhận(?:\s+diện)?\s+)?)\s*(?:sai|nhầm)(?:\s+(?:trong|với\s+xác\s+suất))?\s+{_TAXI_NUMBER}"),

    # 2. Symbolic & tabular per-color conditional reliability (handles asymmetric reliability)
    ("report_p", rf"P\(\s*(?:(?:nhân\s+chứng\s+)?(?:báo|khai)\s+(?:xe\s+(?:màu\s+)?)?)?{_TAXI_COLOR_R}\s*\|\s*(?:(?:chiếc\s+)?(?:xe|taxi)\s+(?:thật(?:\s+sự)?\s+(?:là\s+|có\s+màu\s+|màu\s+)?)?)?{_TAXI_COLOR}\s*\)\s*=\s*{_TAXI_NUMBER}"),
    ("rate", rf"trong\s+số\s+(?:các\s+)?xe\s+{_TAXI_COLOR}[,\s]+(?:có\s+)?{_TAXI_NUMBER}\s+(?:được\s+(?:nhận(?:\s+diện)?|báo|khai)\s+đúng(?:\s+là)?|bị\s+(?:nhận(?:\s+diện)?|báo|khai)\s+(?:sai|nhầm)\s+(?:thành|sang|là))\s+{_TAXI_COLOR_R}"),
    ("report_reverse", rf"(?:nhân\s+chứng\s+)?(?:báo\s+nhầm|nhận\s+nhầm|nhầm|khai\s+nhầm)\s+(?:xe\s+)?{_TAXI_COLOR}\s+(?:thành|sang|là)\s+(?:xe\s+|màu\s+)?{_TAXI_COLOR_R}(?:\s+(?:trong|với\s+xác\s+suất|là|=|:))?\s*{_TAXI_NUMBER}"),
    ("report_front", rf"(?:xác\s+suất|tỷ\s+lệ)\s+(?:nhân\s+chứng\s+)?(?:báo\s+nhầm|khai\s+nhầm|báo|khai|nói)\s+(?:đúng\s+(?:là\s+)?|nhầm\s+(?:thành|sang|là)\s+|sai\s+(?:thành|sang|là)\s+)?(?:xe\s+|màu\s+)?{_TAXI_COLOR_R}\s+{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR}\s*(?:là|bằng|=|:)?\s*{_TAXI_NUMBER}"),
    ("report", rf"{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR}[,:\s]+(?:thì\s+)?(?:(?:nhân\s+chứng|người\s+làm\s+chứng|họ|witness)\s+)?(?:cũng\s+)?(?:báo\s+nhầm|khai\s+nhầm|nhận\s+nhầm|báo|khai|nói|nhận(?:\s+diện)?|reports?|says?)\s+(?:đúng\s+(?:là\s+)?|nhầm\s+(?:là|thành|sang)\s+|sai\s+(?:là|thành|sang)\s+|thành\s+|sang\s+|là\s+|xe\s+(?:là\s+)?)?{_TAXI_COLOR_R}(?:\s+(?:trong|với\s+xác\s+suất|là|=|:))?\s*{_TAXI_NUMBER}"),
    ("report_follow", rf"(?:và|nhưng|còn)\s+(?:báo|khai)\s+(?:nhầm\s+(?:thành|sang|là)\s+|sai\s+(?:thành|sang|là)\s+|đúng\s+(?:là\s+)?)?{_TAXI_COLOR_R}\s+(?:với\s+xác\s+suất\s+|là\s+|=|:)?\s*{_TAXI_NUMBER}"),
    ("correct", rf"{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR}[,:\s]+(?:thì\s+)?(?:nhân\s+chứng\s+(?:nhận(?:\s+diện)?|phân\s+biệt|nói|báo)\s+(?:đúng|chính\s+xác)|(?:tỷ\s+lệ\s+(?:nhận(?:\s+diện)?\s+|báo\s+)?|độ\s+(?:chính\s+xác|tin\s+cậy)\s+(?:của\s+nhân\s+chứng\s+)?)(?:đúng\s+)?(?:là\s+)?|người\s+làm\s+chứng\s+nói\s+đúng\s+trong|con\s+số\s+tương\s+ứng\s+là|witness\s+(?:is\s+)?(?:correct|accurate)\s*)\s*(?:trong|với\s+xác\s+suất|là|=|:)?\s*{_TAXI_NUMBER}"),
    ("error", rf"{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR}[,:\s]+(?:thì\s+)?(?:nhân\s+chứng\s+(?:nhận(?:\s+diện)?|nói|báo)\s+(?:sai|nhầm)|(?:tỷ\s+lệ\s+)?(?:báo\s+|nhận\s+)?(?:sai|nhầm)(?:\s+là)?)\s*(?:trong|với\s+xác\s+suất|là|=|:)?\s*{_TAXI_NUMBER}"),
    ("correct", rf"(?:độ\s+(?:chính\s+xác|tin\s+cậy)|tỷ\s+lệ\s+(?:nhận\s+diện\s+|báo\s+)?đúng|xác\s+suất\s+(?:nhận(?:\s+diện)?|báo)\s+đúng)\s+(?:của\s+)?(?:nhân\s+chứng\s+)?(?:là\s+|bằng\s+)?{_TAXI_NUMBER}\s+(?:khi|nếu|đối\s+với|cho|với)\s+(?:xe\s+)?(?:là\s+|màu\s+)?{_TAXI_COLOR}"),
    ("correct", rf"(?:độ\s+(?:chính\s+xác|tin\s+cậy)|tỷ\s+lệ\s+(?:nhận\s+diện\s+|báo\s+)?đúng|xác\s+suất\s+(?:nhận(?:\s+diện)?|báo)\s+đúng)\s+(?:của\s+)?(?:nhân\s+chứng\s+)?(?:khi\s+xe\s+là\s+|cho\s+|đối\s+với\s+|với\s+|của\s+)(?:xe\s+|màu\s+)?{_TAXI_COLOR}\s*(?:là|bằng|=|:)?\s*{_TAXI_NUMBER}"),
    ("correct", rf"(?:nhân\s+chứng\s+)?(?:phân\s+biệt|nhận(?:\s+diện)?|nói|báo)\s+(?:đúng|chính\s+xác)\s+{_TAXI_NUMBER}\s+(?:khi|nếu|đối\s+với|cho|với)\s+(?:xe\s+)?(?:là\s+|màu\s+)?{_TAXI_COLOR}"),
    ("correct", rf"(?:nhân\s+chứng\s+)?(?:phân\s+biệt|nhận(?:\s+diện)?|nhận|nói|báo|đúng)\s+(?:đúng\s+)?(?:cho\s+|đối\s+với\s+|với\s+|về\s+)?(?:xe\s+|màu\s+)?{_TAXI_COLOR}\s+(?:chính\s+xác\s+|đúng\s+)?(?:trong|với\s+xác\s+suất|là|bằng|=|:)?\s*{_TAXI_NUMBER}"),
    ("correct", rf"(?:nhân\s+chứng\s+)?(?:phân\s+biệt|nhận(?:\s+diện)?)\s+(?:đúng|chính\s+xác)\s+{_TAXI_NUMBER}\s+(?:xe\s+)?{_TAXI_COLOR}"),
    ("correct", rf"luôn\s+nhận(?:\s+diện)?\s+đúng\s+(?:xe\s+)?{_TAXI_COLOR}\s*\({_TAXI_NUMBER}\)"),
    ("correct", rf"(?:the\s+)?(?:witness\s+)?(?:correctly\s+)?identifies\s+(?:the\s+)?{_TAXI_COLOR}\s+(?:cabs?|taxis?)?\s*(?:correctly\s+)?(?:in\s+|for\s+)?{_TAXI_NUMBER}(?:\s+of\s+the\s+time)?"),
    ("error", rf"(?:nhận(?:\s+diện)?\s+(?:sai|nhầm)|báo\s+(?:sai|nhầm)|khai\s+(?:sai|nhầm)|sai|nhầm)\s+(?:khi\s+xe\s+(?:là\s+)?|đối\s+với\s+|cho\s+|với\s+)?(?:xe\s+|màu\s+)?{_TAXI_COLOR}\s+(?:trong|với\s+xác\s+suất|là|=|:)?\s*{_TAXI_NUMBER}"),
    ("error", rf"(?:nhận(?:\s+diện)?\s+(?:sai|nhầm)|báo\s+(?:sai|nhầm)|khai\s+(?:sai|nhầm)|sai|nhầm)\s+{_TAXI_NUMBER}\s+(?:khi\s+xe\s+(?:là\s+)?|đối\s+với\s+|cho\s+|với\s+)?(?:xe\s+|màu\s+)?{_TAXI_COLOR}"),
    ("correct_follow", rf"(?:còn|nhưng|và|,)\s+{_TAXI_NUMBER}\s+(?:khi|nếu|đối\s+với|cho|với)\s+(?:xe\s+)?(?:là\s+|màu\s+)?{_TAXI_COLOR}"),
    ("correct_follow", rf"(?:còn|nhưng|và|,)\s+(?:khi\s+xe\s+(?:là\s+)?|đối\s+với\s+|với\s+|cho\s+)?(?:xe\s+|màu\s+)?{_TAXI_COLOR}\s*(?:thì\s+)?(?:(?:nhân\s+chứng\s+)?(?:nhận\s+)?đúng\s+)?(?:chỉ\s+)?(?:là|bằng|=|:)?\s*{_TAXI_NUMBER}"),
    ("correct_follow", rf"(?:and|while|,)\s+(?:identifies\s+)?(?:the\s+)?{_TAXI_COLOR}\s+(?:cabs?|taxis?)?\s*(?:correctly\s+)?(?:in\s+)?{_TAXI_NUMBER}(?:\s+of\s+the\s+time)?"),

    # 3. Prior (base rate) patterns
    ("prior", rf"{_TAXI_COLOR}\s+(?:chiếm|là|có\s+tỷ\s+lệ)\s+{_TAXI_NUMBER}"),
    ("prior", rf"{_TAXI_NUMBER}\s+(?:tổng\s+)?(?:số\s+)?(?:xe\s+)?(?:taxi\s+)?(?:vụ\s+tai\s+nạn\s+)?(?:trong\s+thành\s+phố\s+)?(?:(?:là\s+do|là|do|của|có\s+màu|thuộc)\s+)?(?:(?:của\s+)?(?:hãng|màu)\s+|màu\s+)?(?:taxi\s+)?{_TAXI_COLOR}"),
    ("prior", rf"{_TAXI_NUMBER}\s+of\s+(?:the\s+)?(?:cabs|taxis)\s+are\s+{_TAXI_COLOR}"),
    ("prior", rf"{_TAXI_NUMBER}\s+(?:cabs?|taxis?)\s+are\s+{_TAXI_COLOR}"),
    ("prior", rf"(?:hãng\s+(?:taxi\s+)?)?{_TAXI_COLOR}\s+(?:\([^)]*\)\s*)?(?:đã\s+)?(?:dính\s+líu\s+tới|gây\s+ra)\s+{_TAXI_NUMBER}"),
    ("prior", rf"(?:tỷ\s+lệ|xác\s+suất(?:\s+ban\s+đầu)?|hệ\s+số\s+gốc)(?:\s+(?:số|xe|của|taxi|hãng|màu))*\s+{_TAXI_COLOR}\s*(?:\([^)]*\)\s*|(?:từ|from)\s+\d+(?:[.,]\d+)?\s*(?:%|phần\s+trăm|percent|/\s*\d+)?\s+)?(?:là|bằng|thành|sang|lên|xuống|còn|ở(?:\s+mức)?|mức|to|is|=|:)?\s*{_TAXI_NUMBER}"),
    ("prior", rf"thuộc\s+{_TAXI_COLOR}\s*\({_TAXI_NUMBER}\)"),
    ("prior", rf"P\(\s*(?:xe\s+)?{_TAXI_COLOR}\s*\)\s*=\s*{_TAXI_NUMBER}"),
    ("prior_bare", rf"(?:hãng\s+(?:taxi\s+)?|xe\s+|màu\s+)?{_TAXI_COLOR}\s*(?:[:=–-]\s*|\s+){_TAXI_NUMBER}(?!\s*(?:of\s+the\s+time|của\s+thời\s+gian|khi|nếu|được\s+khai|bị\s+khai))"),
    ("prior_bare", rf"{_TAXI_NUMBER}\s+(?:của\s+)?{_TAXI_COLOR}\b"),
)

_TAXI_NO_WITNESS_RE = re.compile(
    r"(?:(?:vẫn\s+)?(?:chưa|không|chẳng|vắng|thiếu|bỏ\s+qua|trước\s+khi|khi\s+chưa|nếu\s+chưa|nếu\s+không)\s+(?:có\s+)?(?:bất\s+kỳ\s+|bất\s+cứ\s+)?"
    r"(?:lời\s+khai|nhân\s+chứng|người\s+làm\s+chứng|thông\s+tin\s+(?:từ\s+)?nhân\s+chứng)|"
    r"nhân\s+chứng\s+(?:không|chưa|chẳng)\s+(?:nhìn\s+thấy|thấy|nhớ|chắc|rõ|báo|khai|nói|nhận\s+diện|xác\s+định|có\s+mặt)|"
    r"chưa\s+(?:khai|báo|nói)\s+(?:gì|màu)|"
    r"(?:không|chưa)\s+ai\s+(?:nhìn\s+thấy|chứng\s+kiến|báo|khai)|"
    r"(?:chỉ\s+(?:là\s+|nêu\s+)?giả\s+định|chưa\s+xác\s+nhận\s+(?:có\s+)?(?:lời\s+khai|nhân\s+chứng)|"
    r"chưa\s+biết\s+nhân\s+chứng\s+báo\s+màu\s+gì)|"
    r"\b(?:no|without|missing|absent)\s+(?:an?\s+)?(?:eyewitness|witness|testimony)\b)",
    re.IGNORECASE,
)

_TAXI_AMBIGUOUS_COLOR_RE = re.compile(
    r"(?:màu\s+xanh|xe\s+xanh|taxi\s+xanh|hãng\s+xanh|(?:báo|khai|nói|nhận\s+diện|là)\s+(?:xe\s+|taxi\s+|màu\s+)?xanh)\b"
    r"(?!\s+(?:nước\s+biển|dương|da\s+trời|lá|lục))",
    re.IGNORECASE,
)

_TAXI_FOREIGN_COLOR_RE = re.compile(
    r"(?:hãng\s+|màu\s+|báo\s+|khai\s+|xe\s+)(đỏ|vàng|đen|trắng|tím|cam|red|yellow|black|white)\b",
    re.IGNORECASE,
)

_TAXI_OBS_RE = re.compile(
    rf"(?:(?:(?:một\s+|(?:hai|ba|bốn|\d+)\s+|cả\s+(?:hai|ba|\d+)\s+)?(?:nhân\s+chứng|người\s+làm\s+chứng|họ|người\s+ấy|người\s+thứ\s+(?:nhất|hai|ba|1|2|3)|witness(?:\s*(?:\d+|[A-D]))?)\s*(?:(?:\d+|[A-D]|thứ\s+(?:nhất|hai|ba|1|2|3))\s*)?(?:độc\s+lập\s+)?(?:đã\s+)?(?:vừa\s+)?(?:cùng\s+|đều\s+)?|"
    rf"(?:,|;|\bvà|\brồi|\bsau\s+đó|\bnhưng(?:\s+cũng)?|\bcũng|\blại|\bcùng|\bđều)\s+(?:cả\s+(?:hai|ba|\d+)\s+|tất\s+cả\s+)?(?:đã\s+|vừa\s+|lại\s+|cũng\s+)?(?:cùng\s+|đều\s+)?)"
    rf"(?:(?:báo|khai|nói|nhận\s+diện|cho\s+biết|khẳng\s+định|xác\s+nhận(?:\s+(?:đã\s+)?(?:nhìn\s+)?thấy)?|nhìn\s+thấy|bảo|thấy|reports?|reported|says?|identifies|identified)(?!\s*(?:sai|nhầm)\b)(?:\s+(?:báo|khai))?)"
    rf"(?:\s+(?:đã\s+)?(?:nhìn\s+)?thấy)?"
    rf"(?:\s+(?:rằng\s+)?(?:một\s+)?(?:chiếc\s+)?(?:xe\s+taxi|xe|taxi|cab)(?:\s+gây\s+tai\s+nạn)?(?:\s+(?:là|có\s+màu|màu|thuộc\s+hãng))?|\s+(?:xe\s+)?(?:là|có\s+màu|xe\s+có\s+màu|màu|as|a))?|"
    rf"(?:theo\s+)?(?:lời\s+khai|thông\s+tin)(?:\s+của\s+nhân\s+chứng)?[,:\s]+(?:là|rằng|cho\s+thấy)?\s*(?:(?:chiếc\s+)?xe\s+)?(?:là|có\s+màu|màu)?)\s*"
    rf"(?P<obs>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})(?:\s+(?:cabs?|taxis?))?",
    re.IGNORECASE,
)

_TAXI_OBS_OR_RE = re.compile(
    rf"(?:nhân\s+chứng|lời\s+khai)\s+[^.?!\n]{{0,40}}?"
    rf"(?:(?:{_TAXI_BLUE_ALIASES})\s+(?:hay|hoặc|or)\s+(?:{_TAXI_GREEN_ALIASES})"
    rf"|(?:{_TAXI_GREEN_ALIASES})\s+(?:hay|hoặc|or)\s+(?:{_TAXI_BLUE_ALIASES}))",
    re.IGNORECASE,
)

_TAXI_TARGET_RE = re.compile(
    rf"(?:(?:khả\s+năng|xác\s+suất|probability)\s+(?:để\s+|that\s+|cho\s+)?(?:nó|(?:the\s+)?(?:chiếc\s+)?(?:xe|taxi|cab)(?:\s+(?:đó|này|gây(?:\s+ra)?(?:\s+vụ)?\s+tai\s+nạn|involved\s+in\s+the\s+accident))?)\s+"
    rf"(?:(?:thật\s+sự|thực\s+sự|thực\s+tế|thực\s+chất|thật|actually|truly)\s+)?(?:(?:là|có|thuộc|mang|is|was)\s+)?(?:(?:chiếc\s+)?(?:xe|taxi)\s+)?(?:hãng\s+|màu\s+)?(?P<t>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})"
    rf"|(?:khả\s+năng|xác\s+suất)\s+(?:đó\s+là\s+)?(?:chiếc\s+)?(?:xe|taxi)\s+(?:màu\s+|hãng\s+)?(?P<t2>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})(?:\s+gây\s+tai\s+nạn)?"
    rf"|P\(\s*(?:(?:chiếc\s+)?(?:xe|taxi)(?:\s+(?:gây\s+tai\s+nạn|thật(?:\s+sự)?))?\s*(?:là\s+|màu\s+)?)?(?P<tp>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})\s*\|)",
    re.IGNORECASE,
)

_TAXI_TARGET_OR_RE = re.compile(
    rf"(?:khả\s+năng|xác\s+suất)[^?.\n]{{0,60}}?(?:là|thuộc|có\s+màu|màu)\s+(?:hãng\s+|màu\s+)?"
    rf"(?:(?:{_TAXI_BLUE_ALIASES})\s+(?:hay|hoặc|or)\s+(?:{_TAXI_GREEN_ALIASES})|"
    rf"(?:{_TAXI_GREEN_ALIASES})\s+(?:hay|hoặc|or)\s+(?:{_TAXI_BLUE_ALIASES}))"
    rf"(?!\s+thay\s+vì)",
    re.IGNORECASE,
)

_TAXI_HYPOTHETICAL_PREFIX_RE = re.compile(
    r"\b(?:nếu|giả\s+sử|giả\s+định|giả\s+thiết|đặt\s+giả\s+thiết|"
    r"trong\s+(?:trường\s+hợp|kịch\s+bản)\s+giả\s+(?:sử|định)|"
    r"chẳng\s+hạn|ví\s+dụ|suppose|imagine|assuming|hypothetically|if)\b",
    re.IGNORECASE,
)

_TAXI_MULTI_WITNESS_COUNT_RE = re.compile(
    r"\b(?P<cnt>hai|ba|bốn|2|3|4|two|three|four)\s+(?:nhân\s+chứng|người\s+làm\s+chứng|witnesses)(?:\s+độc\s+lập)?\b|"
    r"\b(?P<both>cả\s+hai|cả\s+2|both)\s+(?:nhân\s+chứng|người\s+làm\s+chứng|witnesses)\b",
    re.IGNORECASE,
)
_TAXI_MANY_WITNESS_RE = re.compile(
    r"\b(?:nhiều|các)\s+(?:nhân\s+chứng|người\s+làm\s+chứng|witnesses)\b",
    re.IGNORECASE,
)
_TAXI_NUMBERED_WITNESS_RE = re.compile(
    r"\b(?:nhân\s+chứng|người\s+làm\s+chứng|witness)\s*(?:thứ\s+)?(?P<wid>1|2|3|4|nhất|hai|ba|bốn|A|B|C|D)\b|"
    r"\bngười\s+thứ\s+(?P<wid2>nhất|hai|ba|bốn|1|2|3|4)\b",
    re.IGNORECASE,
)
_TAXI_INDEPENDENCE_RE = re.compile(
    r"(?:độc\s+lập(?:\s+có\s+điều\s+kiện|\s+với\s+nhau)?|conditionally\s+independent|independent(?:ly)?(?:\s+witnesses)?)",
    re.IGNORECASE,
)
_TAXI_JOINT_AGREE_RE = re.compile(
    r"(?:cả\s+(?:hai|ba|\d+)(?:\s+người|\s+nhân\s+chứng)?\s+(?:đều\s+|cùng\s+)?|cùng\s+|đều\s+|tất\s+cả\s+(?:cùng\s+|đều\s+)?|both\s+|all\s+)"
    r"(?:báo|khai|nói|nhìn\s+thấy|nhận\s+diện|report(?:ed|s)?|saw|say)",
    re.IGNORECASE,
)


def _canon_taxi_color(raw: str) -> str:
    folded = _nfc(raw).casefold().strip()
    if "blue" in folded or "nước biển" in folded or "dương" in folded or "da trời" in folded:
        return "Blue"
    return "Green"


def _canon_witness_id(raw: str) -> str:
    norm = _nfc(raw).casefold().strip()
    mapping = {"nhất": "1", "hai": "2", "ba": "3", "bốn": "4"}
    return mapping.get(norm, norm.upper())


def _parse_taxi_count_word(raw: str) -> int:
    norm = _nfc(raw).casefold().strip()
    mapping = {"hai": 2, "two": 2, "2": 2, "ba": 3, "three": 3, "3": 3, "bốn": 4, "four": 4, "4": 4}
    return mapping.get(norm, 2)


def _extract_taxi_reliabilities_in_segment(
    segment: str,
    *,
    override_prior_spans: Sequence[Tuple[int, int]] = (),
    base_offset: int = 0,
    allow_prior: bool = True,
) -> Tuple[Dict[str, Fraction], set[Tuple[int, int]], List[Tuple[int, int]], List[str], List[Dict[str, Any]], Optional[str]]:
    """Extract prior and witness reliability bindings inside a text segment."""
    q = _nfc(segment)
    has_color_specific_reliability = bool(
        re.search(
            rf"(?:{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR_NC}|"
            rf"(?:độ\s+(?:chính\s+xác|tin\s+cậy)|nhận(?:\s+diện)?\s+(?:đúng|sai|nhầm)|phân\s+biệt\s+đúng|báo\s+(?:đúng|sai|nhầm)|khai\s+(?:đúng|sai|nhầm)|identifies)\s+(?:(?!(?:nhân\s+chứng|witness)\s+(?:nói|báo|khai|nhận\s+diện|says?|reports?|identifies)\b)[^.?!;\n]){{0,40}}?{_TAXI_COLOR_NC}|"
            rf"(?:xác\s+suất|tỷ\s+lệ)\s+(?:nhân\s+chứng\s+)?(?:báo|khai)[^.?!;\n]{{0,30}}?{_TAXI_COLOR_NC}\s+{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR_NC}|"
            rf"P\(\s*(?:(?:nhân\s+chứng\s+)?(?:báo|khai)\s+(?:xe\s+)?)?{_TAXI_COLOR_NC}\s*\|\s*(?:(?:chiếc\s+)?(?:xe|taxi)\s+(?:thật(?:\s+sự)?\s+(?:là\s+)?)?)?{_TAXI_COLOR_NC}\s*\)\s*=\s*{_TAXI_NUMBER})",
            q,
            re.IGNORECASE,
        )
    )
    prior_witness_guard_re = re.compile(
        r"\b(?:nhận(?:\s+diện)?|phân\s+biệt|chính\s+xác|đúng|sai|nhầm|báo|khai|accuracy|correctly)\s*$",
        re.IGNORECASE,
    )
    prior_sentence_witness_re = re.compile(
        r"\b(?:nhân\s+chứng|nhận(?:\s+diện)?|phân\s+biệt|độ\s+(?:chính\s+xác|tin\s+cậy)|tin\s+cậy|"
        r"báo\s+(?:đúng|sai|nhầm|nhầm)|khai\s+(?:đúng|sai|nhầm)|identifies|accuracy|correctly|witness)\b",
        re.IGNORECASE,
    )

    values: Dict[str, Fraction] = {}
    value_spans: set[Tuple[int, int]] = set()
    condition_spans: List[Tuple[int, int]] = []
    conflicts: List[str] = []
    bindings: List[Dict[str, Any]] = []

    def put(key: str, value: Fraction, quote: str) -> None:
        if key in values and values[key] != value:
            conflicts.append(f"{key} ({_format_conflict_value(values[key])} vs {_format_conflict_value(value)})")
        values[key] = value
        bindings.append({"field": key, "value": str(value), "origin": "question", "quote": quote})

    def _preceding_cond_color(pos: int) -> Optional[str]:
        sent_start = max(
            q.rfind(".", 0, pos),
            q.rfind("?", 0, pos),
            q.rfind("!", 0, pos),
            q.rfind(";", 0, pos),
            q.rfind("\n", 0, pos),
        )
        seg = q[sent_start + 1 : pos]
        matches = list(re.finditer(rf"{_TAXI_COND_LEAD}\s+{_TAXI_SUBJECT_COLOR}", seg, re.IGNORECASE))
        if matches:
            return _canon_taxi_color(matches[-1].group("c"))
        return None

    # 1. Per-N fleet counts & explicit ratios (prior)
    if allow_prior:
        for pm in _TAXI_FLEET_PAIR_RE.finditer(q):
            tot_span = pm.span("tot")
            if any(lo <= base_offset + tot_span[0] and base_offset + tot_span[1] <= hi for lo, hi in override_prior_spans):
                value_spans.add(pm.span())
                continue
            tot_v = _parse_rational(pm.group("tot"))
            n1_v = _parse_rational(pm.group("n1"))
            n2_v = _parse_rational(pm.group("n2"))
            c1 = _canon_taxi_color(pm.group("c"))
            c2 = _canon_taxi_color(pm.group("c2"))
            if tot_v is None or tot_v <= 0 or n1_v is None or n2_v is None:
                return values, value_spans, condition_spans, conflicts, bindings, "invalid_rate"
            if n1_v < 0 or n2_v < 0 or c1 == c2:
                return values, value_spans, condition_spans, conflicts, bindings, "conflicting_parameters"
            if n1_v + n2_v != tot_v:
                conflicts.append(f"prior ({_format_conflict_value(n1_v)} + {_format_conflict_value(n2_v)} != {_format_conflict_value(tot_v)})")
            value_spans.add(pm.span())
            condition_spans.append(pm.span())
            p_blue = (n1_v / tot_v) if c1 == "Blue" else (n2_v / tot_v)
            put("prior", p_blue, pm.group(0))

        for sm in _TAXI_FLEET_SINGLE_RE.finditer(q):
            if any(not (sm.end() <= s[0] or sm.start() >= s[1]) for s in value_spans):
                continue
            if any(lo <= base_offset + sm.start() and base_offset + sm.end() <= hi for lo, hi in override_prior_spans):
                value_spans.add(sm.span())
                continue
            tot_raw = sm.group("tot") or sm.group("tot_front")
            n_raw = sm.group("n") or sm.group("n_front")
            c_raw = sm.group("c") or sm.group("r")
            tot_v = _parse_rational(tot_raw)
            n_v = _parse_rational(n_raw)
            if tot_v is None or tot_v <= 0 or n_v is None or not (0 <= n_v <= tot_v):
                return values, value_spans, condition_spans, conflicts, bindings, "rate_out_of_range"
            value_spans.add(sm.span())
            condition_spans.append(sm.span())
            canon_c = _canon_taxi_color(c_raw)
            ratio = n_v / tot_v
            put("prior", ratio if canon_c == "Blue" else Fraction(1) - ratio, sm.group(0))

        for r_kind, r_pat in _TAXI_RATIO_PATTERNS:
            for rm in r_pat.finditer(q):
                if any(not (rm.end() <= s[0] or rm.start() >= s[1]) for s in value_spans):
                    continue
                if any(lo <= base_offset + rm.start() and base_offset + rm.end() <= hi for lo, hi in override_prior_spans):
                    value_spans.add(rm.span())
                    continue
                c1 = _canon_taxi_color(rm.group("c"))
                c2 = _canon_taxi_color(rm.group("c2"))
                if c1 == c2:
                    return values, value_spans, condition_spans, conflicts, bindings, "conflicting_parameters"
                if r_kind == "mul":
                    mul_v = _parse_rational(rm.group("mul"))
                    if mul_v is None or mul_v <= 0:
                        return values, value_spans, condition_spans, conflicts, bindings, "invalid_rate"
                    p_c1 = mul_v / (mul_v + Fraction(1))
                else:
                    a1 = _parse_rational(rm.group("a1"))
                    a2 = _parse_rational(rm.group("a2"))
                    if a1 is None or a2 is None or a1 < 0 or a2 < 0 or (a1 + a2) == 0:
                        return values, value_spans, condition_spans, conflicts, bindings, "invalid_rate"
                    p_c1 = a1 / (a1 + a2)
                value_spans.add(rm.span())
                condition_spans.append(rm.span())
                put("prior", p_c1 if c1 == "Blue" else Fraction(1) - p_c1, rm.group(0))

    # 2. Standard reliability & prior patterns
    for action, pattern in _TAXI_PATTERNS:
        if not allow_prior and action in {"prior", "prior_bare"}:
            continue
        for m in re.finditer(pattern, q, re.IGNORECASE):
            n_span = m.span("n")
            if any(not (n_span[1] <= s[0] or n_span[0] >= s[1]) for s in value_spans):
                continue
            if action in {"sym_correct_unqualified", "sym_error_unqualified"} and has_color_specific_reliability:
                continue
            if action == "correct_follow":
                if not has_color_specific_reliability:
                    continue
                sent_start = max(
                    q.rfind(".", 0, m.start()),
                    q.rfind("?", 0, m.start()),
                    q.rfind("!", 0, m.start()),
                    q.rfind(";", 0, m.start()),
                    q.rfind("\n", 0, m.start()),
                )
                if not prior_sentence_witness_re.search(q[sent_start + 1 : m.start()]):
                    continue
            follow_cond_color: Optional[str] = None
            if action == "report_follow":
                follow_cond_color = _preceding_cond_color(m.start())
                if follow_cond_color is None:
                    continue
            if action in {"prior", "prior_bare"}:
                if any(lo <= base_offset + n_span[0] and base_offset + n_span[1] <= hi for lo, hi in override_prior_spans):
                    value_spans.add(n_span)
                    condition_spans.append(m.span())
                    continue
                prefix_before_num = q[max(0, n_span[0] - 28) : n_span[0]]
                if prior_witness_guard_re.search(prefix_before_num):
                    continue
                clause_start = max(
                    q.rfind(".", 0, m.start()),
                    q.rfind("?", 0, m.start()),
                    q.rfind("!", 0, m.start()),
                    q.rfind(";", 0, m.start()),
                    q.rfind("\n", 0, m.start()),
                )
                if action == "prior_bare" and prior_sentence_witness_re.search(q[clause_start + 1 : m.start()]):
                    continue
                # Guard plain "COLOR là X%" inside witness condition/likelihood clauses
                if action == "prior" and re.search(rf"^{_TAXI_COLOR_NC}\s+là\s+", m.group(0), re.I):
                    if prior_sentence_witness_re.search(q[clause_start + 1 : m.start()]) or re.search(
                        r"\b(?:khi|nếu|when|if)\b[^.?!;\n]{0,40}$",
                        q[clause_start + 1 : m.start()],
                        re.I,
                    ):
                        continue

            value_spans.add(n_span)
            condition_spans.append(m.span())
            raw_n = m.group("n").strip()
            v = _parse_rational(raw_n, allow_percent=True)
            if v is None:
                return values, value_spans, condition_spans, conflicts, bindings, "invalid_rate"
            if not (Fraction(0) <= v <= Fraction(1)):
                return values, value_spans, condition_spans, conflicts, bindings, "rate_out_of_range"

            if action in {"sym_correct", "sym_correct_unqualified"}:
                for c in ("blue", "green"):
                    put(c, v, m.group(0))
            elif action in {"sym_error", "sym_error_unqualified"}:
                for c in ("blue", "green"):
                    put(c, Fraction(1) - v, m.group(0))
            elif action in {"prior", "prior_bare"}:
                canon_c = _canon_taxi_color(m.group("c"))
                put("prior", v if canon_c == "Blue" else Fraction(1) - v, m.group(0))
            elif action in {"correct", "correct_follow"}:
                canon_c = _canon_taxi_color(m.group("c"))
                put(canon_c.lower(), v, m.group(0))
                gloss = re.match(
                    rf"\s*\(\s*(?:sai|nhầm)\s+{_TAXI_NUMBER}\s*\)",
                    q[m.end() :],
                    re.IGNORECASE,
                )
                if gloss:
                    value_spans.add((m.end() + gloss.start("n"), m.end() + gloss.end("n")))
                    g_val = _parse_rational(gloss.group("n").strip(), allow_percent=True)
                    if g_val is not None:
                        put(canon_c.lower(), Fraction(1) - g_val, m.group(0))
            elif action == "error":
                canon_c = _canon_taxi_color(m.group("c"))
                put(canon_c.lower(), Fraction(1) - v, m.group(0))
            elif action == "report_follow":
                canon_c = str(follow_cond_color)
                canon_r = _canon_taxi_color(m.group("r"))
                is_err_verb = bool(
                    re.search(r"\b(?:sai|nhầm)\b", m.group(0), re.IGNORECASE)
                    and canon_r == canon_c
                )
                put(canon_c.lower(), (Fraction(1) - v) if (is_err_verb or canon_r != canon_c) else v, m.group(0))
            elif action in {"report", "report_front", "rate", "report_reverse", "report_p"}:
                canon_c = _canon_taxi_color(m.group("c"))
                canon_r = _canon_taxi_color(m.group("r"))
                is_err_verb = bool(
                    action in {"report", "report_front"}
                    and re.search(r"\b(?:sai|nhầm)\b", m.group(0), re.IGNORECASE)
                    and canon_r == canon_c
                )
                if is_err_verb:
                    put(canon_c.lower(), Fraction(1) - v, m.group(0))
                else:
                    put(canon_c.lower(), (Fraction(1) - v) if canon_r != canon_c else v, m.group(0))

    return values, value_spans, condition_spans, conflicts, bindings, None


_TAXI_PER_WITNESS_OBS_RE = re.compile(
    rf"(?:^|[\s,;])(?:(?:báo|khai|nói|nhận\s+diện|xác\s+nhận(?:\s+(?:đã\s+)?(?:nhìn\s+)?thấy)?|nhìn\s+thấy|reports?|reported|says?|identifies|identified)(?!\s*(?:sai|nhầm)\b))"
    rf"(?:\s+(?:xe|màu|là|có\s+màu))*\s*(?P<obs>{_TAXI_BLUE_ALIASES}|{_TAXI_GREEN_ALIASES})(?:\s+(?:cabs?|taxis?))?",
    re.IGNORECASE,
)


def _extract_observations_in_segment(
    segment: str,
    condition_spans: Sequence[Tuple[int, int]],
    *,
    allow_bare_report_verb: bool = False,
) -> List[Tuple[str, str]]:
    """Extract non-hypothetical witness observations `(color, quote)` inside a segment."""
    q = _nfc(segment)
    obs_list: List[Tuple[str, str]] = []
    seen_obs_spans: set[Tuple[int, int]] = set()
    patterns: Sequence[re.Pattern[str]] = (
        (_TAXI_OBS_RE, _TAXI_PER_WITNESS_OBS_RE) if allow_bare_report_verb else (_TAXI_OBS_RE,)
    )
    for pat in patterns:
        for m in pat.finditer(q):
            obs_span = m.span("obs")
            if obs_span in seen_obs_spans:
                continue
            if any(lo <= obs_span[0] < hi for lo, hi in condition_spans):
                continue
            clause_start = max(
                q.rfind(".", 0, m.start()),
                q.rfind("?", 0, m.start()),
                q.rfind("!", 0, m.start()),
                q.rfind(";", 0, m.start()),
                q.rfind(",", 0, m.start()),
                q.rfind("\n", 0, m.start()),
            )
            prefix_clause = q[clause_start + 1 : m.start()]
            if _TAXI_HYPOTHETICAL_PREFIX_RE.search(prefix_clause):
                continue
            sent_start = max(
                q.rfind(".", 0, m.start()),
                q.rfind("?", 0, m.start()),
                q.rfind("!", 0, m.start()),
                q.rfind(";", 0, m.start()),
                q.rfind("\n", 0, m.start()),
            )
            prefix_sent = q[sent_start + 1 : m.start()]
            sent_end_candidates = [
                idx
                for idx in (
                    q.find(".", m.end()),
                    q.find("?", m.end()),
                    q.find("!", m.end()),
                    q.find(";", m.end()),
                    q.find("\n", m.end()),
                )
                if idx != -1
            ]
            sent_end = min(sent_end_candidates) if sent_end_candidates else len(q)
            suffix_sent = q[m.end() : sent_end]
            if _TAXI_HYPOTHETICAL_PREFIX_RE.search(prefix_sent) and re.search(r"\b(?:thì|then)\b", suffix_sent, re.IGNORECASE):
                continue
            if re.search(r"\b(?:xác\s+suất|khả\s+năng)\s+(?:để|mà)?\s*$", prefix_clause, re.IGNORECASE) or re.search(
                r"^\s*(?:khi\s+xe|nếu\s+xe|với\s+xác\s+suất|\d+\s*(?:%|/\s*\d+))",
                suffix_sent,
                re.IGNORECASE,
            ):
                continue
            seen_obs_spans.add(obs_span)
            obs_list.append((_canon_taxi_color(m.group("obs")), m.group(0)))
    return obs_list


def _verify_taxi_arithmetic(
    prior_blue: Fraction,
    witnesses: Sequence[Tuple[str, Fraction, Fraction]],
    target: str,
    post: Fraction,
) -> Dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 50
        p_b = Decimal(prior_blue.numerator) / Decimal(prior_blue.denominator)
        p_g = Decimal(1) - p_b
        for w_obs, acc_b, acc_g in witnesses:
            ab = Decimal(acc_b.numerator) / Decimal(acc_b.denominator)
            ag = Decimal(acc_g.numerator) / Decimal(acc_g.denominator)
            lb = ab if w_obs == "Blue" else (Decimal(1) - ab)
            lg = (Decimal(1) - ag) if w_obs == "Blue" else ag
            num_b = p_b * lb
            num_g = p_g * lg
            tot = num_b + num_g
            if tot <= 0:
                return {"method": "decimal_sequential_bayes", "verified": False}
            p_b = num_b / tot
            p_g = num_g / tot
        indep = p_b if target == "Blue" else p_g
        post_dec = Decimal(post.numerator) / Decimal(post.denominator)
        diff = abs(indep - post_dec)
        prob_sum = abs((p_b + p_g) - Decimal(1))
    verified = bool(diff < Decimal("1e-24") and prob_sum < Decimal("1e-24") and Decimal(0) <= indep <= Decimal(1))
    return {
        "method": "decimal_sequential_bayes",
        "value": _format_decimal_clean(indep, sig_digits=8),
        "verified": verified,
        "invariants": {
            "posterior_in_0_1": True,
            "posterior_sum_equals_1": bool(prob_sum < Decimal("1e-24")),
            "witness_count": len(witnesses),
        },
    }


def _taxi_query_allows_source_premises(
    q: str,
    values: Mapping[str, Any],
    override_prior_spans: Sequence[Tuple[int, int]],
    is_multi_witness: bool,
) -> bool:
    """Allow source premise fallback only for direct textbook-scenario queries without overrides or counterfactuals."""
    if is_multi_witness or override_prior_spans:
        return False
    if any(k in values for k in ("prior", "blue", "green")):
        return False
    has_source_ref = bool(
        _has_explicit_source_page_scope(q)
        or re.search(
            r"(?:theo|trong|của|dựa\s+(?:vào|trên))\s+[^.?!\n]{0,50}\b"
            r"(?:bài(?:\s+toán)?\s+taxi|sách|tài\s+liệu|ví\s+dụ(?:\s+gốc|\s+taxi)?|trang\s*\d+|chương\s*\d+|kahneman)\b",
            q,
            re.IGNORECASE,
        )
    )
    if not has_source_ref:
        return False
    if re.search(
        r"\b(?:thay(?:\s+vì|\s+cho)?|đổi|sửa|cập\s+nhật|nếu|giả\s+sử|giả\s+định|giả\s+thiết|đặt\s+giả\s+thiết|"
        r"suppose|imagine|assuming|hypothetically|if|instead\s+of|rather\s+than)\b",
        q,
        re.IGNORECASE,
    ):
        return False
    return True


def _extract_taxi_source_premises(
    source_chunk: Dict[str, Any],
    chunks: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Fraction], List[Dict[str, Any]], Optional[str]]:
    """Extract verified prior and reliability premises from same-page chunks of `source_chunk`."""
    target_key = (
        source_chunk.get("doc_id"),
        source_chunk.get("material_id"),
        source_chunk.get("page_num"),
    )
    same_page: List[Tuple[int, int, Dict[str, Any]]] = []
    for orig_idx, chunk in enumerate(chunks or ()):
        if not _chunk_is_safe(chunk):
            continue
        ckey = (chunk.get("doc_id"), chunk.get("material_id"), chunk.get("page_num"))
        if ckey != target_key:
            continue
        c_idx = chunk.get("chunk_index") if isinstance(chunk.get("chunk_index"), int) else orig_idx
        same_page.append((c_idx, orig_idx, chunk))
    same_page.sort(key=lambda item: (item[0], item[1]))

    merged_vals: Dict[str, Fraction] = {}
    merged_binds: List[Dict[str, Any]] = []
    for _, _, chunk in same_page:
        raw_text = str(chunk.get("text") or "")
        safe_sents: List[str] = []
        for para in _split_paragraphs_with_context(raw_text):
            if _EXTRACTION_GAP_RE.search(para) or _paragraph_is_untrusted_or_negated(para, para):
                continue
            folded = _fold_soft_hyphens(para)
            for sent in re.split(r"(?<=[.!?])\s+", folded):
                s_clean = sent.strip()
                if not s_clean:
                    continue
                if re.search(
                    r"\b(?:nếu|giả\s+sử|giả\s+định|giả\s+thiết|if|suppose|assuming|hypothetically)\b",
                    s_clean,
                    re.IGNORECASE,
                ):
                    continue
                safe_sents.append(s_clean)
        if not safe_sents:
            continue
        c_vals, _, _, c_confs, c_binds, c_err = _extract_taxi_reliabilities_in_segment(
            " ".join(safe_sents),
            allow_prior=True,
        )
        if c_err or c_confs:
            return {}, [], "conflicting_parameters"
        for k in ("prior", "blue", "green"):
            if k in c_vals:
                if k in merged_vals and merged_vals[k] != c_vals[k]:
                    return {}, [], "conflicting_parameters"
                merged_vals[k] = c_vals[k]
        for b in c_binds:
            merged_binds.append({
                **b,
                "origin": "source",
                "doc_id": chunk.get("doc_id"),
                "page_num": chunk.get("page_num"),
                "chunk_index": chunk.get("chunk_index"),
            })
    return merged_vals, merged_binds, None


def _parse_taxi_query(q: str) -> Tuple[Optional[Dict[str, Any]], Optional[CalcOutcome]]:
    """Parse and validate a Bayesian taxi query independently of source lookup."""
    ledger: Dict[str, Any] = {"calls": 0, "rule": "taxi", "bindings": []}

    def fail(text: str, status: str, reason_code: Optional[str] = None) -> CalcOutcome:
        ledger["status"] = status
        return CalcOutcome(
            topic="taxi",
            status=status,
            answer=text,
            reason_code=reason_code,
            ledger=ledger,
        )

    # Substitute explicit supplied scalar variable assignments (e.g. "p = 15%") when referenced outside
    t_assigns, t_assign_spans, t_assign_conflicts, _ = _extract_variable_assignments(q, allow_percent=True)
    if t_assign_conflicts:
        return None, fail(
            f"Giá trị biến được gán mâu thuẫn nhau: {', '.join(t_assign_conflicts)}.",
            "clarify",
            "conflicting_parameters",
        )
    taxi_bound_vars: Dict[str, str] = {}
    if t_assigns:
        q_masked = _mask_spans(q, t_assign_spans)
        used_vars = {
            var: data
            for var, data in t_assigns.items()
            if var.casefold() != "a"
            and re.search(rf"\b{re.escape(var)}\b(?!\s*[.(])", q_masked)
        }
        if used_vars:
            q_sub = _mask_spans(q, t_assign_spans)
            for var, (val, unit, _) in used_vars.items():
                val_str = str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"
                repl = val_str + (f" {unit}" if unit and unit != "%" else "")
                q_sub = re.sub(rf"\b{re.escape(var)}\b(?!\s*[.(])", repl, q_sub)
                taxi_bound_vars[var] = _format_fraction(val)
            q = " ".join(q_sub.split())

    if re.search(
        r"\b(?:rồi|sau\s+đó)\s+(?:nhân|chia|cộng|trừ)\b|"
        r"\b(?:gấp\s+(?:đôi|ba|\d+\s+lần)|nhân\s+(?:đôi|ba|\d+))\s+(?:xác\s+suất|kết\s+quả)\b|"
        r"\b(?:bình\s+phương|căn\s+bậc\s+hai)\s+(?:xác\s+suất|kết\s+quả)\b",
        q,
        re.IGNORECASE,
    ):
        return None, fail(
            "Câu hỏi yêu cầu thêm phép biến đổi số học ngoài kết luận hậu nghiệm của quy tắc Bayes.",
            "invalid",
            "unsupported_or_ambiguous_operation",
        )

    if _TAXI_NO_WITNESS_RE.search(q):
        return None, fail(
            "Chưa có lời khai thực tế của nhân chứng (hoặc câu hỏi chỉ nêu giả định khi chưa có lời khai), nên chưa thể tính xác suất hậu nghiệm sau lời khai theo quy tắc Bayes; cần bổ sung màu nhân chứng thực tế báo.",
            "clarify",
            "no_witness_testimony",
        )

    foreign = _TAXI_FOREIGN_COLOR_RE.search(q)
    if foreign:
        return None, fail(
            f"Bài toán Bayes taxi trong tài liệu chỉ xét hai hãng Blue và Green; chưa đủ dữ kiện hoặc quy tắc cho màu «{foreign.group(1)}».",
            "invalid",
            "unsupported_color",
        )

    if _TAXI_AMBIGUOUS_COLOR_RE.search(q):
        return None, fail(
            "Màu «xanh» trong câu hỏi chưa phân biệt rõ Blue (xanh nước biển/xanh dương) hay Green (xanh lá cây); vui lòng nêu rõ màu cụ thể.",
            "clarify",
            "ambiguous_color",
        )

    if _TAXI_OBS_OR_RE.search(q):
        return None, fail(
            "Chưa rõ nhân chứng thực tế báo màu Blue hay Green (đang nêu dạng «hoặc/hay»); cần chỉ rõ một màu lời khai cụ thể.",
            "clarify",
            "ambiguous_witness_report",
        )

    if _TAXI_TARGET_OR_RE.search(q):
        return None, fail(
            "Chưa rõ cần tính xác suất cho hãng xe nào (Blue hay Green); vui lòng nêu rõ một màu xe cần hỏi.",
            "clarify",
            "ambiguous_target",
        )

    # Identify explicitly contrasted source-example / replaced prior spans without swallowing user's new numbers
    override_prior_spans: List[Tuple[int, int]] = []
    for ov_m in re.finditer(
        r"(?:thay\s+(?:vì|cho)\s+[^.?!;\n()]{1,90}?(?:như\s+sách|trong\s+sách|trong\s+tài\s+liệu|ví\s+dụ\s+gốc|của\s+sách)|"
        r"thay\s+(?:vì|cho)\s+(?:tỷ\s+lệ\s+|hệ\s+số\s+gốc\s+|giả\s+định\s+)?\d[^.?!;\n()]*?(?=(?:,\s*(?:nay|giờ|bây\s+giờ|ở\s+đây|còn|ta\s+có|xét|giả\s+sử|ở\s+bài|nhân\s+chứng|use|we\s+have)|[.;?!()]|$))|"
        r"(?:thay|đổi|sửa)\s+(?:tỷ\s+lệ|hệ\s+số\s+gốc)[^.?!;\n()]{0,45}?\s+(?P<old>từ\s+\d+(?:[.,]\d+)?\s*(?:%|phần\s+trăm|percent|/\s*\d+)?)(?=\s+(?:bằng|thành|sang|lên|xuống)\s+)|"
        r"(?:thay|đổi|sửa)\s+(?:tỷ\s+lệ\s+|hệ\s+số\s+gốc\s+)?\d[^.?!;\n()]{1,75}?(?=(?:\s+(?:bằng|thành|sang)\s+))|"
        r"(?:instead\s+of|rather\s+than)\s+(?:the\s+(?:book|textbook|original)\s+)?\d[^.?!;\n()]*?(?=(?:,\s*(?:use|we|assume|suppose|now)|[.;?!()]|$))|"
        r"(?:trong\s+sách|theo\s+sách|ví\s+dụ\s+(?:trong\s+sách|gốc))[^.?!;\n]{0,90}?(?=(?:nhưng|còn\s+ở\s+đây|ở\s+bài\s+toán\s+này|xét\s+trường\s+hợp)))",
        q,
        re.IGNORECASE,
    ):
        override_prior_spans.append(ov_m.span("old") if ov_m.groupdict().get("old") is not None else ov_m.span())

    # Detect multi-witness structure BEFORE reducing observations
    multi_count_matches = list(_TAXI_MULTI_WITNESS_COUNT_RE.finditer(q))
    many_witness_m = _TAXI_MANY_WITNESS_RE.search(q)
    numbered_matches = list(_TAXI_NUMBERED_WITNESS_RE.finditer(q))
    distinct_wids: List[str] = []
    for nm in numbered_matches:
        wid = _canon_witness_id(nm.group("wid") or nm.group("wid2"))
        if wid not in distinct_wids:
            distinct_wids.append(wid)

    is_multi_witness = bool(multi_count_matches or many_witness_m or len(distinct_wids) >= 2)
    has_independence = bool(_TAXI_INDEPENDENCE_RE.search(q))
    if is_multi_witness and not has_independence:
        return None, fail(
            "Bài toán có nhiều nhân chứng nhưng chưa nêu rõ giả thiết độc lập có điều kiện giữa các nhân chứng; không thể rút gọn về một lời khai đơn lẻ hay tự nhân xác suất.",
            "clarify",
            "multi_witness_independence_unspecified",
        )
    if many_witness_m and not multi_count_matches and len(distinct_wids) < 2:
        return None, fail(
            "Câu hỏi đề cập nhiều nhân chứng độc lập nhưng chưa nêu rõ số lượng cụ thể, độ tin cậy và lời khai của từng người; không thể rút gọn thành một quan sát.",
            "clarify",
            "multi_witness_ambiguous_parameters",
        )

    # Extract target color cleanly across the whole query
    target_val: Optional[str] = None
    target_conflicts: List[str] = []
    for m in _TAXI_TARGET_RE.finditer(q):
        raw_t = m.group("t") or m.group("t2") or m.group("tp")
        if raw_t:
            t_col = _canon_taxi_color(raw_t)
            if target_val is not None and target_val != t_col:
                target_conflicts.append(f"target ({target_val} vs {t_col})")
            target_val = t_col
            ledger["bindings"].append({"field": "target", "value": t_col, "origin": "question", "quote": m.group(0)})

    # Extract multi-witness or single-witness bindings
    values: Dict[str, Any] = {}
    value_spans: set[Tuple[int, int]] = set()
    condition_spans: List[Tuple[int, int]] = []
    conflicts: List[str] = list(target_conflicts)
    witness_observations: List[Tuple[str, Fraction, Fraction]] = []

    if target_val is not None:
        values["target"] = target_val

    # Track count literals inside multi-witness labels ("2 nhân chứng", "nhân chứng 1") so unbound checker ignores them
    exempt_digit_spans: List[Tuple[int, int]] = []
    for mm in multi_count_matches:
        exempt_digit_spans.append(mm.span())
    for nm in numbered_matches:
        exempt_digit_spans.append(nm.span())

    if is_multi_witness and len(distinct_wids) >= 2:
        # Segment query around numbered witness mentions: prefix (prior / shared reliability) + per-witness blocks
        first_w_pos = numbered_matches[0].start()
        prefix_seg = q[:first_w_pos]
        g_vals, g_vspans, g_cspans, g_confs, g_binds, g_err = _extract_taxi_reliabilities_in_segment(
            prefix_seg,
            override_prior_spans=override_prior_spans,
            base_offset=0,
            allow_prior=True,
        )
        if g_err == "invalid_rate":
            return None, fail("Tỷ lệ hoặc xác suất trong đề không hợp lệ.", "invalid", "invalid_rate")
        if g_err == "rate_out_of_range":
            return None, fail("Có giá trị xác suất nằm ngoài khoảng [0, 1].", "invalid", "rate_out_of_range")
        if g_err == "conflicting_parameters":
            return None, fail("Dữ kiện tỷ lệ xe trong câu hỏi mâu thuẫn nhau.", "clarify", "conflicting_parameters")

        for s in g_vspans:
            value_spans.add(s)
        for s in g_cspans:
            condition_spans.append(s)
        conflicts.extend(g_confs)
        ledger["bindings"].extend(g_binds)
        if "prior" in g_vals:
            values["prior"] = g_vals["prior"]
        shared_blue = g_vals.get("blue")
        shared_green = g_vals.get("green")

        # Group consecutive spans by distinct witness id (if witness 1 appears twice, combine or keep segments)
        target_start = min((m.start() for m in _TAXI_TARGET_RE.finditer(q)), default=len(q))
        per_w_data: Dict[str, Tuple[Optional[str], Optional[Fraction], Optional[Fraction]]] = {}
        for idx, nm in enumerate(numbered_matches):
            wid = _canon_witness_id(nm.group("wid") or nm.group("wid2"))
            seg_start = nm.start()
            seg_end = numbered_matches[idx + 1].start() if idx + 1 < len(numbered_matches) else len(q)
            if seg_start < target_start < seg_end:
                # Only allow target sentence after last sentence break before target
                seg_end = min(seg_end, target_start)
            seg_text = q[seg_start:seg_end]
            w_vals, w_vspans, w_cspans, w_confs, w_binds, w_err = _extract_taxi_reliabilities_in_segment(
                seg_text,
                override_prior_spans=override_prior_spans,
                base_offset=seg_start,
                allow_prior=True,
            )
            if w_err in {"invalid_rate", "rate_out_of_range"}:
                return None, fail("Tỷ lệ hoặc xác suất của nhân chứng nằm ngoài [0, 1] hoặc không hợp lệ.", "invalid", w_err)
            if w_err == "conflicting_parameters":
                conflicts.append(f"witness_{wid}")
            for lo, hi in w_vspans:
                value_spans.add((seg_start + lo, seg_start + hi))
            for lo, hi in w_cspans:
                condition_spans.append((seg_start + lo, seg_start + hi))
            conflicts.extend(w_confs)
            ledger["bindings"].extend(w_binds)
            if "prior" in w_vals:
                if "prior" in values and values["prior"] != w_vals["prior"]:
                    conflicts.append(f"prior ({_format_conflict_value(values['prior'])} vs {_format_conflict_value(w_vals['prior'])})")
                values["prior"] = w_vals["prior"]
            w_obs_list = _extract_observations_in_segment(seg_text, w_cspans, allow_bare_report_verb=True)
            if len(w_obs_list) > 1 and len({c for c, _ in w_obs_list}) > 1:
                conflicts.append(f"observed_w{wid} ({' vs '.join(c for c, _ in w_obs_list)})")
            w_obs = w_obs_list[0][0] if w_obs_list else None

            prev_obs, prev_b, prev_g = per_w_data.get(wid, (None, None, None))
            cur_b = w_vals.get("blue", prev_b)
            cur_g = w_vals.get("green", prev_g)
            if prev_b is not None and "blue" in w_vals and prev_b != w_vals["blue"]:
                conflicts.append(f"witness_{wid}_blue")
            if prev_g is not None and "green" in w_vals and prev_g != w_vals["green"]:
                conflicts.append(f"witness_{wid}_green")
            if prev_obs is not None and w_obs is not None and prev_obs != w_obs:
                conflicts.append(f"witness_{wid}_obs ({prev_obs} vs {w_obs})")
            per_w_data[wid] = (w_obs or prev_obs, cur_b, cur_g)

        # Check joint agreement fallback if witnesses were labelled "nhân chứng 1 và nhân chứng 2 cùng báo Blue"
        if all(per_w_data[wid][0] is None for wid in distinct_wids):
            joint_m = _TAXI_JOINT_AGREE_RE.search(q)
            if joint_m:
                tail_obs = _extract_observations_in_segment(q[joint_m.start() :], [(lo - joint_m.start(), hi - joint_m.start()) for lo, hi in condition_spans if hi > joint_m.start()])
                if len(tail_obs) == 1 or (tail_obs and len({c for c, _ in tail_obs}) == 1):
                    for wid in distinct_wids:
                        _, cb, cg = per_w_data[wid]
                        per_w_data[wid] = (tail_obs[0][0], cb, cg)

        expected_cnt = None
        if multi_count_matches:
            cnt_raw = multi_count_matches[0].group("cnt") or "2"
            expected_cnt = _parse_taxi_count_word(cnt_raw)
        if expected_cnt is not None and expected_cnt != len(distinct_wids):
            return None, fail(
                f"Số lượng nhân chứng nêu ra ({expected_cnt}) không khớp với {len(distinct_wids)} nhân chứng được mô tả; cần nêu rõ đầy đủ từng nhân chứng độc lập.",
                "clarify",
                "multi_witness_ambiguous_parameters",
            )
        for wid in distinct_wids:
            w_obs, wb, wg = per_w_data[wid]
            eff_b = wb if wb is not None else shared_blue
            eff_g = wg if wg is not None else shared_green
            if w_obs is None or eff_b is None or eff_g is None:
                return None, fail(
                    f"Thiếu lời khai hoặc độ chính xác cho nhân chứng {wid}; không thể rút gọn các nhân chứng độc lập thành một quan sát.",
                    "clarify",
                    "multi_witness_ambiguous_parameters",
                )
            witness_observations.append((w_obs, eff_b, eff_g))
        values["observed"] = f"{len(witness_observations)} independent witnesses"
        values["blue"] = witness_observations[0][1]
        values["green"] = witness_observations[0][2]

    else:
        # Either single witness OR multi_count_matches (e.g. "2 nhân chứng độc lập ... cùng báo Blue")
        g_vals, g_vspans, g_cspans, g_confs, g_binds, g_err = _extract_taxi_reliabilities_in_segment(
            q,
            override_prior_spans=override_prior_spans,
            base_offset=0,
            allow_prior=True,
        )
        if g_err == "invalid_rate":
            return None, fail("Tỷ lệ hoặc xác suất trong đề không hợp lệ.", "invalid", "invalid_rate")
        if g_err == "rate_out_of_range":
            return None, fail("Có giá trị xác suất nằm ngoài khoảng [0, 1].", "invalid", "rate_out_of_range")
        if g_err == "conflicting_parameters":
            return None, fail("Dữ kiện tỷ lệ xe trong câu hỏi mâu thuẫn nhau.", "clarify", "conflicting_parameters")
        values.update(g_vals)
        value_spans.update(g_vspans)
        condition_spans.extend(g_cspans)
        conflicts.extend(g_confs)
        ledger["bindings"].extend(g_binds)

        if "prior" not in values and re.search(
            r"hai\s+hãng\s+(?:taxi\s+)?[^.?!\n]{0,60}?(?:(?:có\s+)?(?:số\s+xe|quy\s+mô|tỷ\s+lệ)|hoạt\s+động)\s+(?:bằng|ngang|cân\s+bằng)\s*(?:nhau)?|tỷ\s+lệ\s+(?:hai\s+hãng\s+)?ngang\s+nhau",
            q,
            re.IGNORECASE,
        ):
            values["prior"] = Fraction(1, 2)
            ledger["bindings"].append({"field": "prior", "value": "1/2", "origin": "question", "quote": "hai hãng ngang nhau"})

        obs_found = _extract_observations_in_segment(q, condition_spans)
        if is_multi_witness:
            cnt_raw = multi_count_matches[0].group("cnt") or "2"
            expected_cnt = _parse_taxi_count_word(cnt_raw)
            if not _TAXI_JOINT_AGREE_RE.search(q) or len(obs_found) != 1:
                if len({c for c, _ in obs_found}) > 1:
                    return None, fail(
                        f"Có {expected_cnt} nhân chứng độc lập nhưng lời khai giữa các nhân chứng chưa được gán rõ cho từng người; cần tách rõ nhân chứng nào báo màu nào và độ tin cậy tương ứng.",
                        "clarify",
                        "multi_witness_ambiguous_parameters",
                    )
                return None, fail(
                    f"Cần nêu rõ lời khai và độ chính xác áp dụng cho cả {expected_cnt} nhân chứng độc lập; không thể rút gọn về một nhân chứng.",
                    "clarify",
                    "multi_witness_ambiguous_parameters",
                )
            if "blue" not in values or "green" not in values:
                return None, fail(
                    "Thiếu độ chính xác của các nhân chứng độc lập cho hai màu Blue/Green.",
                    "clarify",
                    "multi_witness_ambiguous_parameters",
                )
            w_obs = obs_found[0][0]
            witness_observations = [(w_obs, values["blue"], values["green"]) for _ in range(expected_cnt)]
            values["observed"] = f"{expected_cnt}x {w_obs} (independent)"
        else:
            for c_obs, obs_quote in obs_found:
                if "observed" in values and values["observed"] != c_obs:
                    conflicts.append(f"observed ({values['observed']} vs {c_obs})")
                values["observed"] = c_obs
                ledger["bindings"].append({"field": "observed", "value": c_obs, "origin": "question", "quote": obs_quote})

    ledger["bound"] = {k: str(v) for k, v in values.items()}

    if conflicts:
        return None, fail(
            f"Dữ kiện trong câu hỏi có mâu thuẫn ở: {', '.join(dict.fromkeys(conflicts))}. Cần kiểm tra và thống nhất lại số liệu.",
            "clarify",
            "conflicting_parameters",
        )

    if re.search(r"\b(?:không\s+(?:phải|nhận\s+đúng|chiếm|báo)|chẳng\s+phải)\b", q, re.IGNORECASE):
        return None, fail(
            "Câu hỏi có phủ định ở điều kiện màu xe hoặc lời khai; cần diễn đạt lại khẳng định rõ ràng cách gắn tỷ lệ và lời khai.",
            "clarify",
            "negated_condition",
        )

    # Check for unbound percentage/fraction/decimal rates
    for m in re.finditer(r"(?<!\d)(?:\d+(?:[.,]\d+)?\s*(?:%|phần\s+trăm|percent|/\s*\d+)|0[.,]\d+)", q, re.IGNORECASE):
        span = m.span()
        if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in value_spans):
            continue
        if any(lo <= span[0] and span[1] <= hi for lo, hi in override_prior_spans):
            continue
        if any(lo <= span[0] and span[1] <= hi for lo, hi in exempt_digit_spans):
            continue
        ctx_before = q[max(0, span[0] - 18) : span[0]].casefold()
        if re.search(r"\b(?:trang|page|slide|chương|chapter|bài|câu)\s*$", ctx_before):
            continue
        return None, fail(
            f"Cần làm rõ cách gắn giá trị «{m.group(0).strip()}» với màu xe hoặc vai trò trong bài toán (tỷ lệ hãng xe hay độ chính xác/nhầm lẫn của nhân chứng).",
            "clarify",
            "unbound_rate",
        )

    return {
        "q": q,
        "values": values,
        "witness_observations": witness_observations,
        "override_prior_spans": override_prior_spans,
        "is_multi_witness": is_multi_witness,
        "taxi_bound_vars": taxi_bound_vars,
        "ledger": ledger,
    }, None


def _solve_taxi(query: str, chunks: Sequence[Dict[str, Any]]) -> CalcOutcome:
    q = _nfc(query).strip()
    source_chunk = find_calc_source("taxi", chunks, query=q)
    if source_chunk is None:
        return CalcOutcome(
            topic="taxi",
            status="no_approved_rule",
            answer=NO_APPROVED_RULE_MESSAGE,
            reason_code="no_approved_rule",
            ledger={"calls": 0, "rule": "taxi", "value": "no_approved_rule"},
        )

    parsed, err = _parse_taxi_query(q)
    if err is not None or parsed is None:
        return err  # type: ignore[return-value]

    q = parsed["q"]
    values: Dict[str, Any] = parsed["values"]
    witness_observations: List[Tuple[str, Fraction, Fraction]] = parsed["witness_observations"]
    override_prior_spans: List[Tuple[int, int]] = parsed["override_prior_spans"]
    is_multi_witness: bool = parsed["is_multi_witness"]
    taxi_bound_vars: Dict[str, str] = parsed["taxi_bound_vars"]
    ledger: Dict[str, Any] = parsed["ledger"]

    def finish(text: str, status: str, reason_code: Optional[str] = None, *, cited: bool = False) -> CalcOutcome:
        ledger["status"] = status
        return CalcOutcome(
            topic="taxi",
            status=status,
            answer=text,
            citation_chunk=source_chunk if cited else None,
            rule_quote=source_chunk["rule_quote"] if cited else "",
            reason_code=reason_code,
            ledger=ledger,
        )

    if _taxi_query_allows_source_premises(q, values, override_prior_spans, is_multi_witness):
        src_vals, src_binds, src_err = _extract_taxi_source_premises(source_chunk, chunks)
        if src_err == "conflicting_parameters":
            return finish(
                "Dữ kiện tỷ lệ gốc hoặc độ tin cậy nhân chứng trong trang tài liệu nguồn không nhất quán.",
                "clarify",
                "conflicting_parameters",
            )
        for k in ("prior", "blue", "green"):
            if k in src_vals and k not in values:
                values[k] = src_vals[k]
        if src_binds:
            ledger["bindings"].extend(src_binds)
            ledger["bound"] = {k: str(v) for k, v in values.items()}

    required_names = {
        "prior": "tỷ lệ ban đầu (hệ số gốc) của xe Blue/Green",
        "blue": "độ chính xác hoặc xác suất báo nhầm khi xe thật là Blue",
        "green": "độ chính xác hoặc xác suất báo nhầm khi xe thật là Green",
        "observed": "màu nhân chứng thực tế báo",
        "target": "màu xe cần tính xác suất",
    }
    missing = [desc for key, desc in required_names.items() if key not in values]
    if missing:
        ledger["missing"] = missing
        return finish(
            "Cần bổ sung " + ", ".join(missing) + ".",
            "clarify",
            "missing_parameters",
        )

    pr: Fraction = values["prior"]
    target: str = str(values["target"])
    if not witness_observations:
        witness_observations = [(str(values["observed"]), values["blue"], values["green"])]

    blue_lik = Fraction(1)
    green_lik = Fraction(1)
    for w_obs, w_blue, w_green in witness_observations:
        blue_lik *= w_blue if w_obs == "Blue" else (Fraction(1) - w_blue)
        green_lik *= (Fraction(1) - w_green) if w_obs == "Blue" else w_green

    blue_num = pr * blue_lik
    green_num = (Fraction(1) - pr) * green_lik
    denom = blue_num + green_num

    if len(witness_observations) == 1:
        acc_blue = witness_observations[0][1]
        acc_green = witness_observations[0][2]
        obs_str = witness_observations[0][0]
        prefix = (
            f"Từ đề: P(Blue)={pr}, nhận đúng Blue={acc_blue}, nhận đúng Green={acc_green}, "
            f"nhân chứng báo {obs_str}. Kết hợp bằng Bayes [S1]: "
        )
        obs_label = f"báo {obs_str}"
    else:
        w_desc = ", ".join(
            f"NC{idx + 1} báo {wo} (đúng Blue={wb}, đúng Green={wg})"
            for idx, (wo, wb, wg) in enumerate(witness_observations)
        )
        prefix = (
            f"Từ đề: P(Blue)={pr}, {len(witness_observations)} nhân chứng độc lập có điều kiện [{w_desc}]. "
            f"Kết hợp tích khả năng hậu nghiệm bằng Bayes [S1]: "
        )
        obs_label = ", ".join(f"NC{idx + 1}={wo}" for idx, (wo, _, _) in enumerate(witness_observations))

    ledger["conditions"] = {
        "prior_blue": str(pr),
        "prior_green": str(Fraction(1) - pr),
        "witness_count": len(witness_observations),
        "conditional_independence": len(witness_observations) > 1,
        "witness_observations": [
            {"witness": idx + 1, "observed": wo, "acc_blue": str(wb), "acc_green": str(wg)}
            for idx, (wo, wb, wg) in enumerate(witness_observations)
        ],
        "target": target,
        **({"variables_bound": taxi_bound_vars} if taxi_bound_vars else {}),
    }

    if denom == 0:
        ledger["conditions"]["positive_evidence_prob"] = False
        return finish(
            prefix + "xác suất lời khai bằng 0 theo dữ kiện; xác suất có điều kiện không xác định.",
            "undefined",
            "zero_evidence_probability",
            cited=True,
        )

    num = blue_num if target == "Blue" else green_num
    post = num / denom
    recomputed = _verify_taxi_arithmetic(pr, witness_observations, target, post)
    if not recomputed["verified"]:
        return finish(
            "Kiểm tra độc lập phép tính xác suất Bayes không nhất quán; từ chối xuất kết quả.",
            "invalid",
            "verification_mismatch",
        )
    ledger["conditions"]["positive_evidence_prob"] = True
    ledger["posterior"] = str(post)
    ledger["recomputed"] = recomputed
    ans = (
        prefix
        + f"P(xe thật {target} | {obs_label}) = ({num}) / ({blue_num} + {green_num}) = {post} ≈ {float(100 * post):.2f}%."
    )
    return finish(ans, "answer", cited=True)


# ---------------------------------------------------------------------------
# Worked example / linked solution & source-expansion predicates
# ---------------------------------------------------------------------------

_WORKED_SOLUTION_CUE_RE = re.compile(
    r"\b(?:lời\s+giải|giải\s*:|đáp\s+án|kết\s+quả|ví\s+dụ|solution|worked\s+example|answer)\b",
    re.IGNORECASE,
)
_MEAN_SUM_DIV_RE = re.compile(
    r"\(\s*([+-]?\d+(?:[.,]\d+)?(?:\s*\+\s*[+-]?\d+(?:[.,]\d+)?)+)\s*\)\s*/\s*(\d+)\b"
)
_AREA_UNIT_TEXT_PATTERNS: Dict[str, re.Pattern[str]] = {
    "m²": re.compile(r"(?:m²|m\^2|\bm2\b|mét\s+vuông|m\s+vuông|square\s+met(?:er|re)s?|sq\.?\s*m\.?)", re.I),
    "cm²": re.compile(r"(?:cm²|cm\^2|\bcm2\b|centimet\s+vuông|centimetres?\s+vuông|xăng-ti-mét\s+vuông|cm\s+vuông|square\s+centimet(?:er|re)s?|sq\.?\s*cm\.?)", re.I),
}


def _strict_page_scope(
    query: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    resolved_query: Optional[str] = None,
) -> Optional[int]:
    scope_q = _nfc(resolved_query or query)
    requested_page = _extract_requested_page(scope_q) if scope_q else None
    if scope_q and requested_page is not None and (
        _has_explicit_source_page_scope(scope_q)
        or any(c.get("page_num") == requested_page for c in (chunks or ()))
    ):
        return requested_page
    return None


def _is_chunk_linked_solution(chunk: Dict[str, Any], norm_queries: set[str]) -> bool:
    eq = " ".join(_nfc(chunk.get("exercise_question") or "").casefold().split())
    if not eq or eq not in norm_queries:
        return False
    raw_text = str(chunk.get("text") or "")
    if not raw_text.strip():
        return False
    if " ".join(_nfc(raw_text).casefold().split()) in norm_queries:
        return False
    if is_unanswered_calculation_source(raw_text):
        return False
    pq = chunk.get("page_quality") or {}
    if pq.get("needs_review") and "unrepresented_formula_or_diagram_suspected" in (pq.get("warnings") or []):
        return False
    state = chunk.get("source_page_state")
    if isinstance(state, str) and state and state not in {"text_verified", "reviewed"}:
        return False
    if _EXTRACTION_GAP_RE.search(raw_text) or _paragraph_is_untrusted_or_negated(raw_text, raw_text):
        return False
    return True


def has_matching_linked_solution(
    query: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    resolved_query: Optional[str] = None,
) -> bool:
    """Return True when `chunks` contains a safe, linked solution for the exact query."""
    norm_queries = {
        " ".join(_nfc(item).casefold().split())
        for item in (query, resolved_query)
        if item and item.strip()
    }
    if not norm_queries:
        return False
    strict_page_num = _strict_page_scope(query, chunks, resolved_query=resolved_query)
    for chunk in chunks or ():
        if strict_page_num is not None and chunk.get("page_num") != strict_page_num:
            continue
        if _is_chunk_linked_solution(chunk, norm_queries):
            return True
    return False


def taxi_needs_source_expansion(
    query: str,
    source_chunk: Optional[Dict[str, Any]],
    chunks: Sequence[Dict[str, Any]],
) -> bool:
    """Return True only when a taxi query relies on same-page textbook premises still missing from chunks."""
    q = _nfc(query).strip()
    parsed, err = _parse_taxi_query(q)
    if err is not None or parsed is None:
        return False
    if not _taxi_query_allows_source_premises(
        parsed["q"],
        parsed["values"],
        parsed["override_prior_spans"],
        parsed["is_multi_witness"],
    ):
        return False
    if source_chunk is not None:
        src_vals, _, src_err = _extract_taxi_source_premises(source_chunk, chunks)
        if src_err is not None:
            return False
        if all(k in src_vals for k in ("prior", "blue", "green")):
            return False
    return True


def _strip_arith_non_ops(part: str) -> str:
    cleaned = re.sub(r"\d+(?:[.,]\d+)?[eE][+-]?\d+", " 1 ", part)
    cleaned = re.sub(r"10\s*\^\s*\{?\s*[+-]?\s*\d+\s*\}?", " 10 ", cleaned)
    cleaned = re.sub(r"\b(?:m|cm|mm|km|dm|s)\s*\^\s*[23]\b", " u ", cleaned, flags=re.I)
    cleaned = re.sub(r"\blog\s*(?:_\{?[2e]\}?|[₂2e]|ₑ)\b", " log ", cleaned, flags=re.I)
    return cleaned


def _part_has_worked_arith_op(lhs: str, rhs: str) -> bool:
    lhs_op = _strip_arith_non_ops(lhs)
    has_bin = bool(
        re.search(
            r"(?<![A-Za-z_])(?:\d+(?:[.,]\d+)?|\))\s*(?:[+*×÷]|(?<!\w)-)\s*(?:\(|[+-]?\d+(?:[.,]\d+)?)",
            lhs_op,
        )
    )
    has_div = bool(
        re.search(
            r"(?<![A-Za-z_])(?:\d+(?:[.,]\d+)?|\))\s*/\s*(?:\(|[+-]?\d+(?:[.,]\d+)?)",
            lhs_op,
        )
    ) and lhs.strip() != rhs.strip().rstrip(".")
    has_log = bool(
        re.search(
            r"\b(?:log|ln)\s*\(?\s*(?:0[.,]\d+|[1-9]\d*(?:[.,]\d+)?(?:\s*/\s*\d+)?)\s*\)?",
            lhs_op,
            re.I,
        )
    )
    return has_bin or has_div or has_log


def _extract_input_nums_from_text(text: str) -> set[Decimal]:
    collapsed = re.sub(r"(?<=\d)\s+(?=\d{3}(?!\d))", "", text)
    collapsed = re.sub(r"(\d)\s*[eE]\s*([+-]?\s*\d+)", lambda m: f"{m.group(1)}E{m.group(2).replace(' ', '')}", collapsed)
    collapsed = re.sub(r"\)\s*/\s*\d+(?:[.,]\d+)?\b", ")", collapsed)
    return extract_numeric_content(collapsed)[0]


def _inspect_worked_sentence(sent: str) -> Tuple[bool, set[Decimal], List[Tuple[List[Decimal], int]]]:
    """Inspect a sentence for a worked calculation equality, input numbers, and mean sum/divisor pairs."""
    s = _fold_soft_hyphens(sent).replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d)\s+(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(\d)\s*[eE]\s*([+-]?\s*\d+)", lambda m: f"{m.group(1)}E{m.group(2).replace(' ', '')}", s)

    sum_div_pairs: List[Tuple[List[Decimal], int]] = []
    for sm in _MEAN_SUM_DIV_RE.finditer(s):
        terms: List[Decimal] = []
        for raw_t in sm.group(1).split("+"):
            nums = extract_numeric_content(raw_t)[0]
            if len(nums) == 1:
                terms.append(next(iter(nums)))
        try:
            div_k = int(sm.group(2))
        except ValueError:
            div_k = 0
        if terms and div_k > 0:
            sum_div_pairs.append((terms, div_k))

    parts = re.split(r"\s*(?:=|≈|(?<=[0-9)\]])\s+\b(?:bằng|được)\b)\s*", s)
    if len(parts) < 2:
        return False, _extract_input_nums_from_text(s), sum_div_pairs

    has_arith_eq = False
    op_indices: set[int] = set()
    for idx in range(len(parts) - 1):
        lhs, rhs = parts[idx], parts[idx + 1]
        rhs_num = bool(
            re.match(
                r"^\(?\s*[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:\s*/\s*\d+(?:[.,]\d+)?)?\s*\)?(?!\s*/\s*(?:ln|log)\b)",
                rhs.strip(),
                re.I,
            )
        )
        if rhs_num and _part_has_worked_arith_op(lhs, rhs):
            has_arith_eq = True
            op_indices.add(idx)

    input_nums: set[Decimal] = set()
    for idx in range(len(parts) - 1):
        if idx > 0 and (idx - 1) in op_indices and idx not in op_indices:
            continue
        input_nums.update(_extract_input_nums_from_text(parts[idx]))
    return has_arith_eq, input_nums, sum_div_pairs


def _fraction_in_worked_text(
    frac: Fraction,
    input_nums: set[Decimal],
    raw_block: str,
    *,
    allow_percent: bool = False,
) -> bool:
    try:
        dec = Decimal(frac.numerator) / Decimal(frac.denominator)
    except (InvalidOperation, ZeroDivisionError):
        dec = None
    if dec is not None and dec in input_nums:
        return True
    if frac.denominator != 1:
        if f"{frac.numerator}/{frac.denominator}" in raw_block.replace(" ", ""):
            return True
    if allow_percent and Fraction(0) <= frac <= Fraction(1):
        pct = frac * 100
        try:
            pct_dec = Decimal(pct.numerator) / Decimal(pct.denominator)
        except (InvalidOperation, ZeroDivisionError):
            pct_dec = None
        if pct_dec is not None and pct_dec in input_nums:
            return True
    return False


def _paragraph_matches_worked_calc(
    topic: str,
    parsed: Mapping[str, Any],
    para: str,
    *,
    allow_prose_worked: bool,
) -> bool:
    folded = _fold_soft_hyphens(para).replace("−", "-").replace("–", "-")
    blocks = [
        b.strip()
        for b in re.split(r"(?=(?:\b(?:ví\s+dụ|bài(?:\s+tập)?|example|problem)\s*\d+\b))", folded, flags=re.I)
        if b.strip()
    ] or [folded]

    for blk in blocks:
        sents = [sn.strip() for sn in re.split(r"(?<=[.!?])\s+|\n+", blk) if sn.strip()]
        has_arith_eq = False
        blk_input_nums: set[Decimal] = set()
        sum_div_pairs: List[Tuple[List[Decimal], int]] = []
        sent_infos: List[Tuple[bool, set[Decimal], List[Tuple[List[Decimal], int]]]] = []
        for sn in sents:
            eq_flag, s_nums, s_pairs = _inspect_worked_sentence(sn)
            sent_infos.append((eq_flag, s_nums, s_pairs))
            if eq_flag:
                has_arith_eq = True
            blk_input_nums.update(s_nums)
            sum_div_pairs.extend(s_pairs)

        has_prose_worked = bool(
            allow_prose_worked
            and not has_arith_eq
            and _WORKED_SOLUTION_CUE_RE.search(blk)
            and re.search(r"(?:=|≈|\bbằng\b|\blà\b|\bđược\b)\s*[+-]?\d", blk, re.I)
        )
        if not has_arith_eq and not has_prose_worked:
            continue

        if topic == "mean":
            values: List[Fraction] = list(parsed["values"])
            eff_values: List[Fraction] = list(parsed["effective_values"])
            pre_op_kind = parsed.get("pre_op_kind")
            post_factor = parsed.get("post_factor")

            target_vals = eff_values if pre_op_kind is not None else values
            if pre_op_kind is not None:
                if pre_op_kind.startswith("remove") and not re.search(
                    r"\b(?:loại(?:\s+bỏ)?|bỏ|ngoại\s+trừ|remove|drop|exclude|omit)\b", blk, re.I
                ):
                    continue
                if pre_op_kind.startswith("replace") and not re.search(
                    r"\b(?:thay(?:\s+thế)?|sửa|đổi|replace)\b", blk, re.I
                ):
                    continue
            if post_factor is not None:
                if not (
                    re.search(r"\b(?:nhân|gấp|multiply|double)\b", blk, re.I)
                    or _fraction_in_worked_text(post_factor, blk_input_nums, blk)
                ):
                    continue

            if not all(_fraction_in_worked_text(v, blk_input_nums, blk) for v in target_vals):
                continue

            has_mean_cue = bool(
                re.search(r"\b(?:trung\s+bình(?:\s+cộng)?|mean|average|arithmetic|x̄)\b", blk, re.I)
            )
            has_div_k = bool(re.search(rf"(?:/|÷|\bchia\s+(?:cho\s+)?)\s*{len(target_vals)}\b", blk, re.I))

            # When an explicit `(a+b+...)/k` form appears, verify count/operands match the requested sample
            if has_arith_eq and sum_div_pairs:
                expected_multiset = sorted(Decimal(v.numerator) / Decimal(v.denominator) for v in target_vals)
                matched_pair = any(
                    div_k == len(target_vals) and sorted(terms) == expected_multiset
                    for terms, div_k in sum_div_pairs
                )
                if not matched_pair:
                    other_worked = any(
                        eq_f and not sp and all(_fraction_in_worked_text(v, blk_input_nums, blk) for v in target_vals)
                        for eq_f, _, sp in sent_infos
                    )
                    if not (other_worked and (has_mean_cue or has_div_k)):
                        continue
            elif not (has_mean_cue or has_div_k):
                continue
            return True

        if topic == "area":
            n_val: Fraction = parsed["n"]
            src_canon: str = parsed["src_canon"]
            dst_canon: str = parsed["dst_canon"]
            src_pat = _AREA_UNIT_TEXT_PATTERNS.get(src_canon)
            dst_pat = _AREA_UNIT_TEXT_PATTERNS.get(dst_canon)
            has_both_units = bool(src_pat and src_pat.search(blk)) and bool(dst_pat and dst_pat.search(blk))
            has_area_cue = has_both_units or (
                bool(re.search(r"\b(?:đổi|quy\s+đổi|chuyển\s+đổi|convert|diện\s+tích|area)\b", blk, re.I))
                and (dst_pat is None or bool(dst_pat.search(blk)))
            )
            if _fraction_in_worked_text(n_val, blk_input_nums, blk) and has_area_cue:
                return True

        if topic == "entropy":
            probs: List[Fraction] = list(parsed["probs"])
            req_unit: str = parsed["req_unit"]
            has_info_cue = bool(
                re.search(
                    r"\b(?:shannon|lượng\s+(?:thông\s+)?tin|độ\s+bất\s+định|bits?|nats?|xác\s+suất|phân\s+phối|probability|distribution)\b"
                    r"|(?<![A-Za-zÀ-ỹ_])(?-i:H)\s*\([^\)]*\)\s*="
                    r"|\b(?:log(?:_\{?[2e]\}?|[₂2e]|ₑ)?|ln)\s*\(",
                    blk,
                    re.I,
                )
            )
            has_ent_cue = bool(re.search(r"\b(?:entropy|entropi|shannon|lượng\s+(?:thông\s+)?tin|độ\s+bất\s+định)\b", blk, re.I))
            has_formula_cue = bool(
                re.search(r"\b(?:log(?:_\{?[2e]\}?|[₂2e]|ₑ)?|ln)\s*\(|log₂", blk, re.I)
                or re.search(r"(?<![A-Za-zÀ-ỹ_])H\s*\(", blk)
            )
            if not (has_info_cue and (has_ent_cue or has_formula_cue)):
                continue
            if req_unit == "nat" and not re.search(r"\b(?:nats?|ln|log_?e)\b|log\s*ₑ", blk, re.I):
                continue
            if not all(_fraction_in_worked_text(p, blk_input_nums, blk, allow_percent=True) for p in probs):
                continue
            expected_prob_decs = {Decimal(p.numerator) / Decimal(p.denominator) for p in probs}
            log_args_mismatch = False
            for lm in re.finditer(r"(?:log(?:_\{?[2e]\}?|[₂2e]|ₑ)?|ln)\s*\(\s*([^)]+?)\s*\)", _strip_arith_non_ops(blk), re.I):
                for arg_num in extract_numeric_content(lm.group(1))[0]:
                    if Decimal(0) < arg_num <= Decimal(1) and arg_num not in expected_prob_decs:
                        log_args_mismatch = True
                        break
                if log_args_mismatch:
                    break
            if log_args_mismatch:
                continue
            return True

        if topic == "taxi":
            if not re.search(
                r"\b(?:bayes|taxi|cab|hậu\s+nghiệm|posterior)\b|(?<![A-Za-zÀ-ỹ_])(?-i:P)\s*\(\s*[^|\)]+\s*\|",
                blk,
                re.I,
            ):
                continue
            vals = parsed["values"]
            req_probs: List[Fraction] = []
            for key in ("prior", "blue", "green"):
                if key in vals and isinstance(vals[key], Fraction):
                    req_probs.append(vals[key])
            if req_probs and all(
                _fraction_in_worked_text(p, blk_input_nums, blk, allow_percent=True)
                or _fraction_in_worked_text(Fraction(1) - p, blk_input_nums, blk, allow_percent=True)
                for p in req_probs
            ):
                return True
            if not req_probs and has_arith_eq:
                return True

    return False


def has_matching_worked_calculation(
    topic: str,
    query: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    resolved_query: Optional[str] = None,
    allow_prose_worked: bool = False,
) -> bool:
    """Return True when `chunks` includes a safe worked calculation matching the valid query."""
    q_eff = _nfc(resolved_query or query).strip()
    if topic == "mean":
        parsed, err = _parse_mean_query(q_eff)
    elif topic == "area":
        parsed, err = _parse_area_query(q_eff)
    elif topic == "entropy":
        parsed, err = _parse_entropy_query(q_eff)
    elif topic == "taxi":
        parsed, err = _parse_taxi_query(q_eff)
        if err is None and parsed is not None:
            vals = parsed["values"]
            has_own = all(k in vals for k in ("prior", "blue", "green", "observed", "target"))
            allows_src = (
                "observed" in vals
                and "target" in vals
                and _taxi_query_allows_source_premises(
                    parsed["q"],
                    vals,
                    parsed["override_prior_spans"],
                    parsed["is_multi_witness"],
                )
            )
            if not (has_own or allows_src):
                return False
    else:
        return False

    if err is not None or parsed is None:
        return False

    strict_page_num = _strict_page_scope(query, chunks, resolved_query=resolved_query)
    norm_queries = {
        " ".join(_nfc(item).casefold().split())
        for item in (query, resolved_query)
        if item and item.strip()
    }

    for chunk in chunks or ():
        if strict_page_num is not None and chunk.get("page_num") != strict_page_num:
            continue
        if not _chunk_is_safe(chunk):
            continue
        raw_text = str(chunk.get("text") or "")
        if not raw_text.strip():
            continue
        if " ".join(_nfc(raw_text).casefold().split()) in norm_queries:
            continue
        if is_unanswered_calculation_source(raw_text):
            continue
        if _EXTRACTION_GAP_RE.search(raw_text):
            continue

        is_rule_chunk = _match_rule_in_chunk(topic, chunk) is not None
        for para in _split_paragraphs_with_context(raw_text):
            if _EXTRACTION_GAP_RE.search(para) or _paragraph_is_untrusted_or_negated(para, para):
                continue
            if _paragraph_matches_worked_calc(
                topic,
                parsed,
                para,
                allow_prose_worked=(allow_prose_worked and not is_rule_chunk),
            ):
                return True
    return False


def has_matching_worked_example_or_solution(
    topic: str,
    query: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    resolved_query: Optional[str] = None,
    allow_prose_worked: bool = False,
) -> bool:
    """Return True if chunks hold a matching linked solution or worked calculation."""
    if has_matching_linked_solution(query, chunks, resolved_query=resolved_query):
        return True
    return has_matching_worked_calculation(
        topic,
        resolved_query or query,
        chunks,
        resolved_query=resolved_query,
        allow_prose_worked=allow_prose_worked,
    )


# ---------------------------------------------------------------------------
# Unified public entry point
# ---------------------------------------------------------------------------


def solve_calc_query(
    query: str,
    chunks: Sequence[Dict[str, Any]],
    *,
    enabled_topics: Optional[Mapping[str, bool]] = None,
    topic_override: Optional[str] = None,
) -> Optional[CalcOutcome]:
    """Evaluate a supported calculation query strictly against retrieved chunks."""
    if topic_override is not None:
        enabled = resolve_enabled_calc_topics(enabled_topics)
        if not enabled.get(topic_override, False):
            return None
        topic = topic_override
    else:
        intent = classify_calc_query(query, enabled_topics=enabled_topics)
        if intent is None:
            return None
        topic = intent.topic

    if topic == "area":
        return _solve_area(query, chunks)
    if topic == "mean":
        return _solve_mean(query, chunks)
    if topic == "entropy":
        return _solve_entropy(query, chunks)
    if topic == "taxi":
        return _solve_taxi(query, chunks)
    return None
