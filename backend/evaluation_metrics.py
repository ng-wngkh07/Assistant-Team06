"""Metrics for held-out answers, independent of the MLX runtime."""

import re
from collections import Counter


_VIET_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]"
)
_ENGLISH_PROSE_FUNC_RE = re.compile(
    r"\b(?:the|is|are|was|were|be|of|to|in|and|or|that|which|this|these|those|"
    r"refers|involves|allows|results|transforms|interprets|from|with|by|for|as|into|order)\b",
    re.IGNORECASE,
)
_EXPLICIT_ENGLISH_REQUEST_RE = re.compile(
    r"\b(?:in\s+english|bằng\s+tiếng\s+anh|nguyên\s+văn\s+tiếng\s+anh|trả\s+lời\s+tiếng\s+anh)\b",
    re.IGNORECASE,
)


def has_language_drift(answer: str) -> bool:
    """Flag substantial Han-script output in the Vietnamese-only answer flow."""
    han = len(re.findall(r"[\u3400-\u9fff]", answer))
    letters = sum(character.isalpha() for character in answer)
    return han >= 10 and han / max(letters, 1) >= 0.05


def has_wrong_output_language(query: str, answer: str) -> bool:
    """Flag substantial all-English prose answers to Vietnamese queries unless English was requested."""
    if not query or not answer:
        return False
    if _EXPLICIT_ENGLISH_REQUEST_RE.search(query):
        return False
    if len(_VIET_DIACRITIC_RE.findall(query)) < 2:
        return False
    cleaned = re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\]", " ", answer, flags=re.I)
    viet_chars = len(_VIET_DIACRITIC_RE.findall(cleaned))
    if viet_chars > 1:
        return False
    ascii_words = re.findall(r"\b[A-Za-z]{2,}\b", cleaned)
    if len(ascii_words) < 10:
        return False
    eng_func_hits = len(_ENGLISH_PROSE_FUNC_RE.findall(cleaned))
    return eng_func_hits >= 4


def has_repetition(answer: str) -> bool:
    """Detect substantial sentences repeated three or more times."""
    text = re.sub(r"\[S\d+\]", "", answer, flags=re.I)
    sentences = [" ".join(s.casefold().split()) for s in re.split(r"[.!?\n]+", text)]
    substantial = [s for s in sentences if len(s.split()) >= 8]
    return any(count >= 3 for count in Counter(substantial).values())


def citation_metrics(answer: str, source_ids: set[str]) -> dict:
    """Require every provided source and reject citations to unknown sources."""
    cited = set(re.findall(r"\[(S\d+)\]", answer))
    return {
        "cited_sources": sorted(cited),
        "citation_tags_valid": bool(cited) and cited.issubset(source_ids),
        "citation_valid": bool(source_ids) and cited == source_ids,
    }


def plain_answer_metrics(answer: str) -> dict:
    """Check only visible format; factual accuracy still needs source review."""
    forbidden = re.search(
        r"(?i)<\s*(?:think|analysis|reasoning)\b|\[S\d+\]|\[[^\]\n]+,\s*Trang\s+\d+\]|"
        r"(?m:^\s*(?:Nguồn(?: tham khảo)?|Trích dẫn|Câu trả lời(?: cuối cùng)?|Giải thích suy luận)\s*:)",
        answer,
    )
    return {"format_valid": bool(answer.strip()) and forbidden is None,
            "repetitive": has_repetition(answer),
            "has_visible_citations": bool(re.search(r"\[S\d+\]|\[[^\]\n]+,\s*Trang\s+\d+\]", answer, re.I))}
