"""Raw books → labelled passage dataset (requirement 2) with a leakage-safe book-level split.

Why split by BOOK and not by passage: neighbouring passages of one novel share character names,
places and plot vocabulary. A random passage split lets a model "pass" by recognising the book
(topic) instead of the author (style). Experiment E3 measures exactly how much that inflates scores.
Passages are also NON-overlapping (the retrieval chunker uses overlap; classification must not).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from ..data.chunk import chunk_text
from ..data.corpus import split_chapters
from ..data.normalize import arabic_ratio

COLUMNS = ["id", "author", "book_id", "title", "chapter", "text", "n_words", "split"]


def assign_book_splits(books: dict[str, list[str]], seed: int = 13) -> dict[tuple[str, str], str]:
    """Whole books → train / val / test, per author (deterministic for a given seed)."""
    out: dict[tuple[str, str], str] = {}
    for author, ids in books.items():
        if len(ids) < 2:
            raise ValueError(f"{author}: need at least 2 books for a book-level split, found {len(ids)}")
        ordered = sorted(ids, key=lambda b: hashlib.sha1(f"{seed}|{author}|{b}".encode()).hexdigest())
        n = len(ordered)
        n_test, n_val = (1, 0) if n == 2 else (max(1, round(0.2 * n)), max(1, round(0.2 * n)))
        for i, book in enumerate(ordered):
            out[(author, book)] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def build_dataset(
    authors: list[str],
    raw_root: Path,
    *,
    target_words: int = 150,
    min_words: int = 60,
    max_per_book: int | None = None,
    seed: int = 13,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict] = []
    books: dict[str, list[str]] = {}
    for author in authors:
        for book_dir in sorted((raw_root / author).glob("*/")):
            meta_file = book_dir / "meta.json"
            if not meta_file.exists():
                continue
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            text = (book_dir / "book.txt").read_text(encoding="utf-8")
            passages: list[tuple[str, str]] = []
            for chapter, body in split_chapters(text):
                for p in chunk_text(body, target_words=target_words, overlap_words=0, min_words=min_words):
                    if len(p.split()) >= min_words and arabic_ratio(p) >= 0.7:
                        passages.append((chapter, p))
            if max_per_book and len(passages) > max_per_book:  # stop one long book dominating
                keep = sorted(rng.sample(range(len(passages)), max_per_book))
                passages = [passages[i] for i in keep]
            if passages:
                books.setdefault(author, []).append(meta["book_id"])
            for i, (chapter, p) in enumerate(passages):
                rows.append({
                    "id": f"{author}-{meta['book_id']}-{i:05d}",
                    "author": author,
                    "book_id": meta["book_id"],
                    "title": meta.get("title", ""),
                    "chapter": chapter,
                    "text": p,
                    "n_words": len(p.split()),
                })
    if not rows:
        raise ValueError(f"no books found under {raw_root} for authors {authors}; run import-epub first")
    splits = assign_book_splits(books, seed)
    df = pd.DataFrame(rows)
    df["split"] = [splits[(a, b)] for a, b in zip(df["author"], df["book_id"], strict=True)]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df[COLUMNS]


def summary(df: pd.DataFrame) -> dict:
    """Numbers for the dataset card."""
    by_author = {}
    for author, g in df.groupby("author"):
        by_author[author] = {
            "passages": int(len(g)),
            "books": int(g["book_id"].nunique()),
            "words": int(g["n_words"].sum()),
            "per_split": {k: int(v) for k, v in g["split"].value_counts().items()},
        }
    return {
        "n_passages": int(len(df)),
        "n_authors": int(df["author"].nunique()),
        "n_books": int(df["book_id"].nunique()),
        "n_words": int(df["n_words"].sum()),
        "words_per_passage_mean": round(float(df["n_words"].mean()), 1),
        "per_split": {k: int(v) for k, v in df["split"].value_counts().items()},
        "by_author": by_author,
    }
