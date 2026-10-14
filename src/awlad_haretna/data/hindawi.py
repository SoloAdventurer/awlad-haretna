"""Polite, cached scraper for hindawi.org book pages.

Before running: read docs/DATA_POLICY.md and verify the CSS selectors in configs/config.yaml
against the live site (they are kept in config so a redesign needs no code change).
If scraping is unreliable, use the EPUB route instead (`awlad-haretna import-epub`).
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.robotparser
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .normalize import arabic_ratio, clean


class HindawiScraper:
    def __init__(self, cfg: dict, cache_dir: Path):
        self.cfg = cfg
        self.base = cfg["base_url"]
        self.sel = cfg["selectors"]
        self.delay = float(cfg.get("delay_seconds", 2.5))
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = cfg["user_agent"]
        self._last = 0.0
        self.robots = urllib.robotparser.RobotFileParser(urljoin(self.base, "/robots.txt"))
        try:
            self.robots.read()
        except Exception:  # if robots can't be read, be conservative
            self.robots = None

    # ---------- HTTP ----------
    def get(self, url: str) -> str:
        key = hashlib.sha1(url.encode()).hexdigest()
        cached = self.cache_dir / f"{key}.html"
        if cached.exists():
            return cached.read_text(encoding="utf-8")
        if self.robots is None or not self.robots.can_fetch(self.cfg["user_agent"], url):
            raise PermissionError(f"robots.txt disallows (or could not be read): {url}")
        wait = self.delay - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self.session.get(url, timeout=30)
        self._last = time.time()
        r.raise_for_status()
        r.encoding = "utf-8"
        cached.write_text(r.text, encoding="utf-8")
        return r.text

    # ---------- parsing ----------
    def book_links(self, contributor_url: str) -> list[str]:
        soup = BeautifulSoup(self.get(contributor_url), "html.parser")
        links = {
            urljoin(self.base, a["href"])
            for a in soup.select("a[href*='/books/']")
            if urlparse(urljoin(self.base, a["href"])).path.strip("/").count("/") == 1
        }
        return sorted(links)

    def chapter_links(self, book_url: str) -> tuple[str, list[str]]:
        soup = BeautifulSoup(self.get(book_url), "html.parser")
        h = soup.select_one(self.sel["book_title"])
        title = h.get_text(strip=True) if h else book_url
        book_path = urlparse(book_url).path
        links: list[str] = []
        for a in soup.select(self.sel["chapter_links"]):
            url = urljoin(self.base, a["href"])
            if urlparse(url).path.startswith(book_path) and url != book_url and url not in links:
                links.append(url)
        return title, links

    def chapter_text(self, url: str) -> str:
        soup = BeautifulSoup(self.get(url), "html.parser")
        body = soup.select_one(self.sel["chapter_body"]) or soup.body
        for tag in body.select("nav, header, footer, script, style, aside, form"):
            tag.decompose()
        paras = [p.get_text(" ", strip=True) for p in body.find_all("p")]
        return clean("\n".join(paras) if paras else body.get_text("\n"))

    # ---------- top level ----------
    def scrape_book(self, book_url: str, author: str, out_root: Path) -> Path | None:
        title, chapters = self.chapter_links(book_url)
        book_id = urlparse(book_url).path.strip("/").split("/")[-1]
        out = out_root / author / book_id
        if (out / "meta.json").exists():
            return out
        texts = []
        for url in chapters:
            t = self.chapter_text(url)
            if len(t.split()) >= 50 and arabic_ratio(t) > 0.6:
                texts.append(f"## {url}\n{t}")
        if not texts:
            return None
        out.mkdir(parents=True, exist_ok=True)
        (out / "book.txt").write_text("\n\n".join(texts), encoding="utf-8")
        meta = {
            "book_id": book_id,
            "title": title,
            "author": author,
            "source": "hindawi-web",
            "url": book_url,
            "scraped": date.today().isoformat(),
            "n_chapters": len(texts),
            "n_words": sum(len(t.split()) for t in texts),
        }
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return out
