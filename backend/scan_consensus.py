"""Local Apple Vision agreement check for printed scans."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess  # nosec B404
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
        proc = subprocess.run(  # nosec B603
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


def _table_matches(lines: list[dict], text: str, delimiter: str) -> dict | None:
    """Check a single rectangular transcript against independent top-left image boxes."""
    transcript = [line for line in text.splitlines() if line.strip()]
    first = next((i for i, line in enumerate(transcript) if delimiter in line), None)
    if first is None:
        return None
    rows = []
    for i, line in enumerate(transcript[first:]):
        if delimiter == "|":
            line = line.strip().removeprefix("|").removesuffix("|")
        cells = [normalize_transcript(cell) for cell in line.split(delimiter)]
        if len(cells) < 2 or not all(cells) or (rows and len(cells) != len(rows[0])):
            return None
        if delimiter == "|" and i == 1 and all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    if len(rows) < 2 or first + len(rows) * len(rows[0]) != len(lines):
        return None

    # Sort observations geometrically, independently of Vision's reading order.
    boxes = []
    for item in lines:
        box = item.get("box")
        if (not isinstance(box, list) or len(box) != 4
                or not all(type(v) in (float, int) and 0 <= v <= 1 for v in box)):
            return None
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            return None
        boxes.append((left, top, right, bottom, normalize_transcript(item["text"])))
    boxes.sort(key=lambda b: b[1] + b[3])
    previous_bottom = 0.0
    for line, box in zip(transcript[:first], boxes[:first]):
        if box[1] < previous_bottom or box[4] != normalize_transcript(line):
            return None
        previous_bottom = box[3]

    grid = []
    width = len(rows[0])
    for index, cells in enumerate(rows):
        start = first + index * width
        row = sorted(boxes[start:start + width])
        top = min(b[1] for b in row)
        bottom = max(b[3] for b in row)
        overlap = min(b[3] for b in row) - max(b[1] for b in row)
        if top < previous_bottom or overlap < 0.5 * (bottom - top):
            return None
        if [b[4] for b in row] != cells:
            return None
        grid.append(row)
        previous_bottom = bottom

    # Columns must form disjoint bands and share a left, center or right alignment.
    previous_right = 0.0
    for column in zip(*grid):
        if min(b[0] for b in column) < previous_right:
            return None
        tolerance = 0.5 * min(b[3] - b[1] for b in column)
        anchors = [(b[0], (b[0] + b[2]) / 2, b[2]) for b in column]
        if min(max(edge) - min(edge) for edge in zip(*anchors)) > tolerance:
            return None
        previous_right = max(b[2] for b in column)
    shape = [len(rows), width]
    return {"table_shape": shape, "layout": "cell_boxes_v1",
            "tables": [{"shape": shape, "titles": transcript[:first], "rows": rows, "spans": []}]}


def _borderless(lines: list[dict], text: str) -> dict | bool | None:
    """Infer rows from independent observations, then verify every transcript row."""
    bands = []
    for item in sorted(lines, key=lambda line: line["box"][1]):
        left, top, right, bottom = item["box"]
        if not bands or top >= bands[-1][0]:
            bands.append((bottom, []))
        bands[-1][1].append((left, normalize_transcript(item["text"])))
    first = next((i for i, (_, band) in enumerate(bands) if len(band) > 1), None)
    if first is None or sum(len(b) > 1 for _, b in bands) < 2:
        return None
    rows = [[value for _, value in sorted(b)] for _, b in bands]
    if any(not cell or "|" in cell for row in rows for cell in row):
        return False
    if len(rows) - first < 3 or any(len(row) != len(rows[first]) for row in rows[first:]):
        return False
    actual = [normalize_transcript(line) for line in text.splitlines() if line.strip()]
    if actual not in ([" ".join(row) for row in rows], [cell for row in rows for cell in row]):
        return False
    # Reuse strict overlap, non-intersection and alignment checks for inferred cells.
    grid = "\n".join("\t".join(row) for row in rows)
    return _table_matches(lines, grid, "\t") or False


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
        if r"\t" in text and r"\n" in text and text.count(r"\t") >= 2:
            text = text.replace(r"\n", "\n").replace(r"\t", "\t")
        delimiter = "\t" if "\t" in text else "|"
        table = sum(delimiter in line for line in text.splitlines()) >= 2
        layout = None
        if len(png) > len(PNG_SIGNATURE) and len(lines) >= 4 and all("box" in line for line in lines):
            from backend.table_geometry import verify_grid
            layout = verify_grid(png, lines, text)
            if layout is False:
                return None
        if table and not layout:
            layout = _table_matches(lines, text, delimiter)
            if not layout:
                return None
        elif not layout and all("box" in item for item in lines) and len(lines) >= 4:
            layout = _borderless(lines, text)
            if layout is False:
                return None
        if not layout and (not norm_ocr or norm_ocr != norm_text):
            return None

        return {
            "engine": ENGINE_NAME,
            "min_confidence": float(min(confidences)),
            "line_count": len(lines),
            "recognition_level": "accurate",
            "language_correction": False,
            "confidence_threshold": MIN_CONFIDENCE,
            "matched": True,
            **(layout or {}),
        }
    except Exception:
        return None
