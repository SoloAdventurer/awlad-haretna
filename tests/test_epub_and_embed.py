import json
import sys
import types

import numpy as np

from awlad_haretna import loader
from awlad_haretna.config import path_for
from awlad_haretna.data.epub_import import import_epub
from awlad_haretna.retrieval.embed import E5Embedder

FILLER = " ".join(["كلمة"] * 30)


def _make_epub(path):
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("test-book")
    book.set_title("الحرافيش (تجريبي)")
    book.set_language("ar")

    def page(file_name, body):
        c = epub.EpubHtml(title=file_name, file_name=file_name, lang="ar")
        c.content = f"<html><body>{body}</body></html>"
        book.add_item(c)
        return c

    cover = page("cover.xhtml", "<h1>الغلاف</h1><p>مؤسسة هنداوي</p>")  # too short → skipped
    english = page("rights.xhtml", f"<p>{' '.join(['All rights reserved.'] * 30)}</p>")  # not Arabic
    # nested <div><p>…</p></div> is what used to duplicate text
    ch1 = page(
        "ch1.xhtml",
        f"<h1>الفصل الأول</h1><div><p>بداية الفقرة 1 {FILLER}</p><p>بداية الفقرة 2 {FILLER}</p></div>",
    )
    ch2 = page("ch2.xhtml", f"<h2>الفصل الثاني</h2><div>بداية الفقرة 3 {FILLER} {FILLER}</div>")
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", cover, english, ch1, ch2]
    epub.write_epub(str(path), book)


def test_epub_import_keeps_text_once_and_skips_front_matter(tmp_path):
    epub_path = tmp_path / "harafish.epub"
    _make_epub(epub_path)

    out = import_epub(epub_path, "mahfouz", tmp_path / "raw")
    text = (out / "book.txt").read_text(encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))

    for marker in ("بداية الفقرة 1", "بداية الفقرة 2", "بداية الفقرة 3"):
        assert text.count(marker) == 1, f"{marker!r} duplicated or missing"
    assert "## الفصل الأول" in text and "## الفصل الثاني" in text
    assert "All rights reserved" not in text and "مؤسسة هنداوي" not in text
    assert meta["n_chapters"] == 2
    assert meta["title"] == "الحرافيش (تجريبي)"


def test_e5_embeds_normalized_text_with_prefixes(monkeypatch):
    seen: dict = {}

    class FakeModel:
        max_seq_length = None

        def __init__(self, name):
            self.name = name

        def encode(self, texts, **kwargs):
            batch = [texts] if isinstance(texts, str) else list(texts)
            seen["texts"] = batch
            return np.ones(4) if isinstance(texts, str) else np.ones((len(batch), 4))

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    emb = E5Embedder("intfloat/multilingual-e5-base")
    emb.encode_passages(["الحَرَافِيشُ"])
    assert seen["texts"] == ["passage: الحرافيش"]  # diacritics stripped, e5 prefix added
    emb.encode_query("مَنْ هُوَ عَاشُورُ؟")
    assert seen["texts"] == ["query: من هو عاشور؟"]
    assert emb.model.max_seq_length == 512


def test_min_score_is_picked_per_backend(monkeypatch, tmp_path):
    real = path_for

    def fake_path_for(key, *parts):
        return tmp_path.joinpath(*parts) if key == "indexes" else real(key, *parts)

    monkeypatch.setattr(loader, "path_for", fake_path_for)  # no index on disk → default backend
    eng = loader.make_engine("mahfouz", offline=True)
    assert eng.min_score == loader.load_config()["retrieval"]["min_score"]["e5"]
