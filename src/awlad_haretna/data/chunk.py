"""Paragraph-aware chunking with word overlap."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    id: str
    author: str
    book_id: str
    title: str
    text: str
    chapter: str = ""
    url: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _split_long(paragraph: str, target: int) -> list[str]:
    words = paragraph.split()
    return [" ".join(words[i : i + target]) for i in range(0, len(words), target)]


def chunk_text(
    text: str,
    *,
    target_words: int = 300,
    overlap_words: int = 50,
    min_words: int = 40,
) -> list[str]:
    """Pack paragraphs into ~target_words chunks; carry `overlap_words` into the next chunk."""
    paragraphs: list[str] = []
    for p in text.split("\n"):
        p = p.strip()
        if not p:
            continue
        paragraphs.extend(_split_long(p, target_words) if len(p.split()) > target_words else [p])

    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for p in paragraphs:
        n = len(p.split())
        if current and count + n > target_words:
            chunks.append("\n".join(current))
            tail = " ".join(" ".join(current).split()[-overlap_words:]) if overlap_words else ""
            current, count = ([tail], len(tail.split())) if tail else ([], 0)
        current.append(p)
        count += n
    if current:
        last = "\n".join(current)
        if chunks and len(last.split()) < min_words:
            chunks[-1] = chunks[-1] + "\n" + last
        else:
            chunks.append(last)
    return [c for c in chunks if len(c.split()) >= min(min_words, 1)]
