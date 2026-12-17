"""Recover rectangular cells from continuous, axis-aligned rules in a scan."""
from __future__ import annotations

import io
import re
import unicodedata
from statistics import median

import numpy as np
from PIL import Image


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def _rules(ink, minimum):
    """Keep long strokes, ignoring short strokes within letters."""
    result = np.zeros_like(ink)
    for y in np.flatnonzero(ink.sum(axis=1) >= minimum):
        for left, right in _runs(ink[y]):
            if right - left >= minimum:
                result[y, left:right] = True
    return result


def _boundaries(mask):
    return [(a + b - 1) // 2 for a, b in _runs(mask)]


def _edge(ink, y, start, end):
    margin = max(3, (end - start) // 10)
    if end - start < 12:
        raise ValueError("Narrow grid interval")
    strip = ink[max(0, y - 2):y + 3, start + margin:end - margin]
    # Short strokes through the middle of a spanning label are not borders.
    coverage = max((b - a for row in strip for a, b in _runs(row)), default=0) / strip.shape[1]
    if 0.12 < coverage < 0.95:
        raise ValueError("Broken border")
    return bool(coverage >= 0.95)


def _cells(ink, xs, ys):
    """Expand from unclaimed corners and verify all internal and external edges."""
    h = [[_edge(ink, y, a, b) for a, b in zip(xs, xs[1:])] for y in ys]
    v = [[_edge(ink.T, x, a, b) for x in xs] for a, b in zip(ys, ys[1:])]
    claimed = set()
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            if (r, c) in claimed:
                continue
            right = next((k for k in range(c + 1, len(xs)) if v[r][k]), None)
            bottom = next((k for k in range(r + 1, len(ys)) if h[k][c]), None)
            if right is None or bottom is None:
                raise ValueError("Open cell")
            for i in range(r, bottom):
                for j in range(c, right):
                    if ((i, j) in claimed or h[i][j] != (i == r)
                            or v[i][j] != (j == c) or not h[bottom][j] or not v[i][right]):
                        raise ValueError("Nonrectangular merge")
                    claimed.add((i, j))
            yield r, c, bottom, right


def _read_cell(boxes, left, top, right, bottom):
    matches = [b for b in boxes if left <= b[0] < b[2] <= right and top <= b[1] < b[3] <= bottom]
    matches.sort(key=lambda b: b[1])
    if not matches or any(a[3] > b[1] for a, b in zip(matches, matches[1:])):
        raise ValueError("Empty or ambiguous cell")
    for box in matches:
        boxes.remove(box)
    return " ".join(b[4] for b in matches)


def _clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _agrees(text, rows):
    # A JSON transcript may contain literal escaped delimiters.
    text = text.replace(r"\n", "\n").replace(r"\t", "\t")
    lines = [s for s in text.splitlines() if s.strip()]
    delimiter = "\t" if "\t" in text else "|"
    if not any(delimiter in s for s in lines):
        return [_clean(s) for s in lines] == [x for row in rows for x in row if x]
    parsed = []
    for line in lines:
        if delimiter == "|":
            line = line.strip().removeprefix("|").removesuffix("|")
        cells = [_clean(s) for s in line.split(delimiter)]
        if delimiter == "|" and all(re.fullmatch(r":?-{3,}:?", s) for s in cells):
            continue
        parsed.append(cells)
    return len(parsed) == len(rows) and all(
        actual == expected or actual == [s for s in expected if s]
        for actual, expected in zip(parsed, rows)
    )


def verify_grid(png, lines, text):
    """Return proof, False for an ambiguous grid, or None for a non-grid page."""
    with Image.open(io.BytesIO(png)) as image:
        width, height = image.size
        ink = np.asarray(image.convert("L")) < 140
    # A letter stem can be longer than a page-relative threshold on short scans.
    glyph_height = median((line["box"][3] - line["box"][1]) * height for line in lines)
    minimum = max(24, round(glyph_height * 1.25))
    horizontal = _rules(ink, max(minimum, width // 12))
    if len(_boundaries(horizontal.any(axis=1))) < 3:
        return None
    vertical = _rules(ink.T, max(minimum, height // 24)).T
    strokes = horizontal | vertical
    boxes = []
    for line in lines:
        x, y, x2, y2 = line["box"]
        if not all(type(a) in (float, int) and 0 <= a <= 1 for a in (x, y, x2, y2)):
            return False
        boxes.append((x * width, y * height, x2 * width, y2 * height, _clean(line["text"])))
    tables = []
    rows = []
    for top, bottom in _runs(strokes.any(axis=1)):
        for left, right in _runs(strokes[top:bottom].any(axis=0)):
            xs = _boundaries(vertical[top:bottom, left:right].any(axis=0))
            ys = _boundaries(horizontal[top:bottom, left:right].any(axis=1))
            if min(len(xs), len(ys)) < 3:
                continue
            titles = sorted((b for b in boxes if b[3] <= top), key=lambda b: b[1])
            for title in titles:
                boxes.remove(title)
                rows.append([title[4]])
            grid = [[""] * (len(xs) - 1) for _ in ys[1:]]
            spans = []
            for r, c, end, stop in _cells(ink[top:bottom, left:right], xs, ys):
                grid[r][c] = _read_cell(boxes, left + xs[c], top + ys[r],
                                        left + xs[stop], top + ys[end])
                if end > r + 1 or stop > c + 1:
                    spans.append([r, c, end - r, stop - c])
            tables.append({"titles": [b[4] for b in titles], "shape": [len(grid), len(grid[0])], "spans": spans, "rows": grid})
            rows.extend(grid)
    if not tables:
        return None
    if boxes or not _agrees(text, rows):
        return False
    return {"layout": "ruled_grid_v2", "tables": tables, "table_shape": tables[0]["shape"]}


def format_tables(tables):
    """Keep column positions and table breaks in retrieval without rewriting raw OCR."""
    return "\n\n".join(
        "\n".join([*table["titles"], *(" | ".join(row) for row in table["rows"])])
        for table in tables
    )
