"""Local Apple Vision agreement check for printed scans."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any

ENGINE_NAME = "apple_vision"
MIN_CONFIDENCE = 0.95
SWIFT_BIN = "/usr/bin/swift"
SWIFT_SCRIPT = Path(__file__).resolve().parent / "vision_ocr.swift"
DEFAULT_TIMEOUT_SECONDS = 30.0
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_UNCERTAIN_MARKER_RE = re.compile(
    r"\[(?:\s*\?+\s*|\s*(?:"
    r"UNCLEAR|UNREADABLE|AMBIGUOUS|UNCERTAIN|ILLEGIBLE|INDISTINCT|BLURRY|UNKNOWN|MISSING|HOLD|"
    r"KHÔNG\s+RÕ|KHÔNG\s+ĐỌC\s+ĐƯỢC|KHÓ\s+ĐỌC|CHƯA\s+RÕ|MỜ"
    r")(?:\s*[:\-–—].*?)?)\]",
    flags=re.IGNORECASE,
)


def normalize_transcript(text: str) -> str:
    """Return NFC-normalized, single-space-collapsed transcript preserving punctuation, digits, and case."""
    nfc = unicodedata.normalize("NFC", text)
    return " ".join(nfc.split())


def has_uncertain_marker(text: str) -> bool:
    """Return True if text contains replacement characters or bracketed uncertainty markers."""
    nfc = unicodedata.normalize("NFC", text)
    if "\ufffd" in nfc:
        return True
    return bool(_UNCERTAIN_MARKER_RE.search(nfc))


def _is_valid_confidence(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


def _run_apple_vision_ocr(
    png: bytes,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[dict[str, Any]] | None:
    """Run local Apple Vision OCR via /usr/bin/swift; return recognized lines or None."""
    if sys.platform != "darwin":
        return None
    if not (os.path.isfile(SWIFT_BIN) and os.access(SWIFT_BIN, os.X_OK)):
        return None
    if not SWIFT_SCRIPT.is_file():
        return None

    try:
        proc = subprocess.run(
            [SWIFT_BIN, str(SWIFT_SCRIPT)],
            input=png,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0 or not proc.stdout:
        return None

    try:
        payload = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict) or payload.get("engine") != ENGINE_NAME:
        return None

    lines = payload.get("lines")
    if not isinstance(lines, list):
        return None
    return lines


def check_scan(png: bytes, text: str) -> dict[str, Any] | None:
    """Verify png against text with independent accurate Apple Vision OCR; return JSON-safe dict or None."""
    try:
        if not isinstance(png, bytes) or not png.startswith(PNG_SIGNATURE):
            return None
        if not isinstance(text, str):
            return None

        if has_uncertain_marker(text):
            return None
        norm_text = normalize_transcript(text)
        if not norm_text:
            return None

        lines = _run_apple_vision_ocr(png)
        if not lines:
            return None

        confidences: list[float] = []
        line_texts: list[str] = []
        for entry in lines:
            if not isinstance(entry, dict):
                return None
            line_text = entry.get("text")
            conf = entry.get("confidence")
            if not isinstance(line_text, str) or not _is_valid_confidence(conf):
                return None
            conf_val = float(conf)
            if conf_val < MIN_CONFIDENCE:
                return None
            confidences.append(conf_val)
            line_texts.append(line_text)

        ocr_raw = "\n".join(line_texts)
        if has_uncertain_marker(ocr_raw):
            return None

        norm_ocr = normalize_transcript(ocr_raw)
        if not norm_ocr or norm_ocr != norm_text:
            return None

        return {
            "engine": ENGINE_NAME,
            "min_confidence": float(min(confidences)),
            "line_count": len(lines),
            "recognition_level": "accurate",
            "language_correction": False,
            "confidence_threshold": MIN_CONFIDENCE,
            "matched": True,
        }
    except Exception:
        return None
