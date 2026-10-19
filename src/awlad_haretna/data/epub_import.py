"""Import EPUBs downloaded manually from hindawi.org (the most reliable route).

Hindawi lets readers download most books as EPUB. Put them in data/epub/{author}/ and run
`awlad-haretna import-epub --author mahfouz`.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from .normalize import arabic_ratio, clean

BLOCKS = ["p", "div", "blockquote", "li"]
HEADINGS = ["h1", "h2", "h3", "h4"]


def _paragraphs(soup: BeautifulSoup) -> list[str]:
    """Text of leaf blocks only, so a <div> wrapping <p>s doesn't repeat their text."""
    out = []
    for el in soup.find_all(BLOCKS):
        if el.find(BLOCKS + HEADINGS):
            continue  # container: its leaf children are visited on their own
        text = el.get_text(" ", strip=True)
        if text:
            out.append(text)
    return out


def _epub_chapters(path: Path) -> tuple[str, list[tuple[str, str]]]:
    from ebooklib import ITEM_DOCUMENT, epub

    book = epub.read_epub(str(path))
    titles = book.get_metadata("DC", "title")
    title = titles[0][0] if titles else path.stem
    chapters: list[tuple[str, str]] = []
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for junk in soup(["script", "style"]):
            junk.decompose()
        heading = soup.find(HEADINGS)
        name = heading.get_text(strip=True) if heading else item.get_name()
        paras = _paragraphs(soup)
        text = clean("\n".join(paras) if paras else soup.get_text("\n"))
        # Skip cover/colophon/copyright pages
        if len(text.split()) < 50 or arabic_ratio(text) < 0.6:
            continue
        chapters.append((name, text))
    return title, chapters


def import_epub(path: Path, author: str, out_root: Path, source_url: str = "") -> Path:
    title, chapters = _epub_chapters(path)
    book_id = hashlib.sha1(path.name.encode()).hexdigest()[:10]
    out = out_root / author / book_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "book.txt").write_text(
        "\n\n".join(f"## {name}\n{text}" for name, text in chapters), encoding="utf-8"
    )
    meta = {
        "book_id": book_id,
        "title": title,
        "author": author,
        "source": "hindawi-epub",
        "source_file": path.name,
        "url": source_url,
        "imported": date.today().isoformat(),
        "n_chapters": len(chapters),
        "n_words": sum(len(t.split()) for _, t in chapters),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
