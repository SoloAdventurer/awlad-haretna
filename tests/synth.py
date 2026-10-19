"""Synthetic Arabic-looking corpus for tests and offline demos of the pipeline.

Authors differ in their function-word habits (the 'style'); every book also has its own character names
(the 'topic' confound that makes random passage splits leak). Not literature — just structurally realistic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LETTERS = list("ابتجحدرزسشعفقكلمنهوي")
FUNCTION = (
    "في من على إلى عن أن ما لا لم كان هذا هذه ذلك التي الذي ثم أو قد كما حتى عند بعد قبل مع "
    "كل غير بين إذا لكن بل"
).split()


def _words(rng, n, lo=3, hi=6):
    return ["".join(rng.choice(LETTERS, size=int(rng.integers(lo, hi + 1)))) for _ in range(n)]


def make_corpus(
    root: Path, authors=("ahmad", "bahaa", "cairo"), books=4, words_per_book=6000, seed=1,
    concentration=0.6, p_names=0.10, p_fav=0.08,
) -> Path:
    """concentration: high → authors' function-word habits are nearly identical (hard).
    p_names: share of tokens that are the book's own character names (the topic confound)."""
    rng = np.random.default_rng(seed)
    shared = _words(rng, 400)
    for a in authors:
        habit = rng.dirichlet(np.ones(len(FUNCTION)) * concentration)  # this author's function-word distribution
        favourites = _words(rng, 120)
        for b in range(books):
            names = _words(rng, 4, 4, 6)
            kinds = rng.choice(4, size=words_per_book, p=[0.40, p_fav, p_names, 0.60 - p_fav - p_names])
            tokens = []
            for k in kinds:
                if k == 0:
                    tokens.append(FUNCTION[int(rng.choice(len(FUNCTION), p=habit))])
                elif k == 1:
                    tokens.append(favourites[int(rng.integers(len(favourites)))])
                elif k == 2:
                    tokens.append(names[int(rng.integers(len(names)))])
                else:
                    tokens.append(shared[int(rng.integers(len(shared)))])
            lines, i, chapter = [], 0, 1
            lines.append(f"## الفصل {chapter}")
            while i < len(tokens):
                para = []
                for _ in range(int(rng.integers(3, 7))):
                    n = int(rng.integers(8, 16))
                    para.append(" ".join(tokens[i:i + n]) + " .")
                    i += n
                lines.append(("– " if rng.random() < 0.2 else "") + " ".join(para))
                if i // 1000 + 1 > chapter:
                    chapter += 1
                    lines.append(f"## الفصل {chapter}")
            book_id = f"{a}{b}"
            out = root / a / book_id
            out.mkdir(parents=True, exist_ok=True)
            (out / "book.txt").write_text("\n".join(lines), encoding="utf-8")
            (out / "meta.json").write_text(
                json.dumps({"book_id": book_id, "title": f"كتاب {a} {b}", "n_words": len(tokens)}, ensure_ascii=False),
                encoding="utf-8",
            )
    return root
