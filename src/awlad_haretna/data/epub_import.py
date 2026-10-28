"""Import EPUBs downloaded manually from hindawi.org (the most reliable route).

Hindawi lets readers download most books as EPUB. Put them in data/epub/{author}/ and run
`awlad-haretna import-epub --author mahfouz`.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import zipfile
from datetime import date
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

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


NS = {
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
}


def _spine_documents(path: Path) -> tuple[str, list[tuple[str, bytes]]]:
    """Title and (name, xhtml) for each spine document, read straight from the zip.

    ebooklib loads every manifest item and raises KeyError when one is missing; many Hindawi
    EPUBs list fonts (Fonts/EversonMono.ttf, Fonts/SimSun.ttf) that aren't in the archive.
    """
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        container = ElementTree.fromstring(z.read("META-INF/container.xml"))
        opf_path = container.find(".//c:rootfile", NS).get("full-path")
        opf = ElementTree.fromstring(z.read(opf_path))
        base = posixpath.dirname(opf_path)
        title_el = opf.find(".//dc:title", NS)
        title = title_el.text.strip() if title_el is not None and title_el.text else path.stem
        manifest = {item.get("id"): item for item in opf.iterfind(".//opf:manifest/opf:item", NS)}
        docs = []
        for ref in opf.iterfind(".//opf:spine/opf:itemref", NS):
            item = manifest.get(ref.get("idref"))
            if item is None or "nav" in (item.get("properties") or "").split():
                continue
            name = posixpath.normpath(posixpath.join(base, unquote(item.get("href"))))
            if name in names:
                docs.append((posixpath.basename(name), z.read(name)))
    return title, docs


def _epub_chapters(path: Path) -> tuple[str, list[tuple[str, str]]]:
    title, docs = _spine_documents(path)
    chapters: list[tuple[str, str]] = []
    for file_name, content in docs:
        soup = BeautifulSoup(content, "html.parser")
        # Hindawi's colophon is long Arabic text (publisher, ISBN, "rights reserved to the family
        # of <author>"), so the length/Arabic filter below keeps it — and it leaks the label.
        if soup.find(class_="copyright") or soup.find(attrs={"epub:type": "copyright-page"}):
            continue
        for junk in soup(["script", "style"]):
            junk.decompose()
        heading = soup.find(HEADINGS)
        name = heading.get_text(strip=True) if heading else file_name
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
