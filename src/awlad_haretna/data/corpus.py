"""raw/{author}/{book}/book.txt  →  processed/{author}/chunks.jsonl"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .chunk import Chunk, chunk_text

HEADING = re.compile(r"^## (.*)$", re.MULTILINE)


def split_chapters(book_text: str) -> list[tuple[str, str]]:
    parts = HEADING.split(book_text)
    if len(parts) == 1:
        return [("", book_text)]
    # parts = [pre, h1, body1, h2, body2, ...]
    return [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def build_chunks(author: str, raw_root: Path, chunk_cfg: dict) -> list[Chunk]:
    chunks: list[Chunk] = []
    for book_dir in sorted((raw_root / author).glob("*/")):
        meta_file = book_dir / "meta.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        text = (book_dir / "book.txt").read_text(encoding="utf-8")
        for chapter, body in split_chapters(text):
            for i, piece in enumerate(chunk_text(body, **chunk_cfg)):
                chunks.append(
                    Chunk(
                        id=f"{meta['book_id']}-{len(chunks):05d}",
                        author=author,
                        book_id=meta["book_id"],
                        title=meta.get("title", ""),
                        chapter=chapter,
                        url=meta.get("url", ""),
                        text=piece,
                        meta={"part": i},
                    )
                )
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in chunks)


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
