"""Plain-text files → the same raw layout as imported EPUBs (data/raw/<author>/<book_id>/).

Use it for your own writing (messages, essays, notes) or any other .txt source. Each file counts as one
"book", and the dataset split is by book, so give an author at least 2 files (3 or more for a
train/validation/test split). Split a long text into several files by month, topic or document.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from .normalize import clean


def import_text(path: Path, author: str, out_root: Path) -> Path:
    text = clean(Path(path).read_text(encoding="utf-8-sig"))
    if not text:
        raise ValueError(f"{path} is empty")
    book_id = hashlib.sha1(Path(path).name.encode()).hexdigest()[:10]
    out = out_root / author / book_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "book.txt").write_text(text, encoding="utf-8")
    meta = {
        "book_id": book_id, "title": Path(path).stem, "author": author, "source": "text-file",
        "source_file": Path(path).name, "url": "", "imported": date.today().isoformat(),
        "n_chapters": 1, "n_words": len(text.split()),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
