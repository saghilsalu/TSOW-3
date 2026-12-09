# questionnaire.py

"""Questionnaire PDF -> (question, answer) rows -> stored WHOLE (no chunking, no vector store).

Docling detects the table; we read its cell grid directly (NOT export_to_dataframe, which may
swallow the first row as a header). Column 1 = question, column 2 = answer.
The rows are kept as plain JSON and sent in full to the LLM on every call (see filler.py).
"""
from __future__ import annotations
import html
import json
import os
import re
import tempfile
from pathlib import Path

from .parsing import get_converter

# only a generic header row is dropped (never a real question)
HEADER_WORDS = {"question", "questions", "parameter", "parameters", "item", "field", "topic",
                "details", "description", "answer", "answers", "response", "responses", "s.no", "no", "no."}


def _clean(t: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(t or "")).strip()


def _table_to_grid(tbl) -> tuple[list[list[str]], set[int]]:
    d = tbl.data
    nr, nc = d.num_rows, d.num_cols
    grid = [[""] * nc for _ in range(nr)]
    merged: set[int] = set()
    for c in d.table_cells:
        r, k = c.start_row_offset_idx, c.start_col_offset_idx
        if r >= nr or k >= nc:
            continue
        text = _clean(c.text)
        if text:
            grid[r][k] = f"{grid[r][k]} {text}".strip()
        if nc > 1 and (getattr(c, "end_col_offset_idx", k + 1) - k) >= nc:
            merged.add(r)                                   # full-width cell = section heading
    return grid, merged


def _markdown_grid(md: str) -> list[list[str]]:
    grid = []
    for line in md.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [_clean(c) for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue                                        # |---|---| separator
        grid.append(cells)
    return grid


def _grid_to_pairs(grid, merged, pairs: list[list[str]], first_table: bool) -> None:
    for ri, row in enumerate(grid):
        cells = [_clean(c) for c in row]
        if not any(cells) or ri in merged:
            continue
        if first_table and ri == 0 and all(c.lower().strip(": ") in HEADER_WORDS for c in cells if c):
            continue
        q = cells[0]
        a = "; ".join(c for c in cells[1:] if c)
        if not q:                                           # continuation row after a page break
            if pairs and a:
                pairs[-1][1] = f"{pairs[-1][1]} {a}".strip()
            continue
        pairs.append([q, a or "(left blank)"])


def extract_qa_pairs(path: str | Path) -> list[tuple[str, str]]:
    doc = get_converter().convert(str(path)).document
    pairs: list[list[str]] = []
    for tbl in doc.tables:
        grid, merged = _table_to_grid(tbl)
        _grid_to_pairs(grid, merged, pairs, first_table=not pairs)
    if not pairs:                                           # fallback: pipe tables in the markdown
        _grid_to_pairs(_markdown_grid(doc.export_to_markdown()), set(), pairs, True)
    if not pairs:
        raise ValueError("No question/answer table found in the questionnaire PDF.")
    return [(q, a) for q, a in pairs]


# ------------------------------------------------------------------ plain storage (no chunks, no embeddings)
def _qfile(data_dir: str | Path, meeting_id: str) -> Path:
    return Path(data_dir) / "meetings" / meeting_id / "questionnaire.json"


def save_questionnaire(data_dir: str | Path, meeting_id: str, pairs: list[tuple[str, str]], title: str = "") -> Path:
    """Store the whole questionnaire as JSON. Re-ingesting replaces it."""
    p = _qfile(data_dir, meeting_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meeting_id": meeting_id, "title": title,
               "rows": [{"question": q, "answer": a} for q, a in pairs]}
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, p)                                  # atomic: the old file stays if this fails
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return p


def load_questionnaire(data_dir: str | Path, meeting_id: str) -> list[tuple[str, str]]:
    """All (question, answer) rows of a meeting, in original order ([] if none stored).
    Falls back to the old q_chunks.json of meetings ingested before this change."""
    try:
        rows = json.loads(_qfile(data_dir, meeting_id).read_text(encoding="utf-8"))["rows"]
        return [(r["question"], r["answer"]) for r in rows]
    except (OSError, ValueError, KeyError):
        pass
    try:
        old = json.loads((Path(data_dir) / "meetings" / meeting_id / "q_chunks.json").read_text(encoding="utf-8"))
        return [(c["question"], c["answer"]) for c in sorted(old, key=lambda c: c.get("row_index", 0))]
    except (OSError, ValueError, KeyError):
        return []


def stored_questionnaires(data_dir: str | Path) -> list[str]:
    """Meeting ids that have a stored questionnaire."""
    root = Path(data_dir) / "meetings"
    if not root.exists():
        return []
    return [d.name for d in sorted(root.iterdir())
            if d.is_dir() and ((d / "questionnaire.json").exists() or (d / "q_chunks.json").exists())]
