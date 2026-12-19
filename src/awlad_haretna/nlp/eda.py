"""Exploratory data analysis (requirement 3): 6 figures + a stats.json for the report."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.normalize import DIACRITICS
from .dataset import summary
from .preprocess import PRESETS, preprocess

PUNCT = re.compile(r"[،؛؟!.:…,;?]")
DIALOGUE = re.compile(r"[«»“”\"]|(?m:^\s*[–—-])")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 130, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def ar(text: str) -> str:
    """Make Arabic render correctly in matplotlib (shaping + right-to-left)."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        # no ligatures: DejaVu Sans has no glyph for ﷲ, so «الله» would draw as an empty box
        reshaper = arabic_reshaper.ArabicReshaper(configuration={"support_ligatures": False})
        return get_display(reshaper.reshape(text))
    except Exception:  # plotting must never fail because of a cosmetic dependency
        return text


def _tokens(df: pd.DataFrame, preset: str) -> dict[str, list[str]]:
    cfg = PRESETS[preset]
    out: dict[str, list[str]] = {}
    for author, g in df.groupby("author"):
        toks: list[str] = []
        for t in g["text"]:
            toks.extend(preprocess(t, cfg).split())
        out[author] = toks
    return out


def fig_length(df, path):
    plt = _plt()
    authors = sorted(df["author"].unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([df.loc[df.author == a, "n_words"] for a in authors], tick_labels=authors, showfliers=False)
    ax.set_ylabel("words per passage")
    ax.set_title("1. Passage length by author")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_class_distribution(df, path):
    plt = _plt()
    counts = df.pivot_table(index="author", columns="split", values="id", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=[c for c in ["train", "val", "test"] if c in counts.columns])
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", stacked=True, ax=ax, rot=0)
    books = df.groupby("author")["book_id"].nunique()
    for i, a in enumerate(counts.index):
        ax.text(i, counts.loc[a].sum(), f"{books[a]} books", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("passages")
    ax.legend(title="split", loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("2. Class distribution (passages per author, by split)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_zipf(tokens_by_author, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    allc = Counter()
    for a, toks in tokens_by_author.items():
        c = Counter(toks)
        allc.update(c)
        freqs = sorted(c.values(), reverse=True)
        ax.loglog(range(1, len(freqs) + 1), freqs, alpha=0.6, label=a)
    freqs = sorted(allc.values(), reverse=True)
    ax.loglog(range(1, len(freqs) + 1), freqs, "k--", label="all")
    ax.set_xlabel("rank")
    ax.set_ylabel("frequency")
    ax.set_title("3. Vocabulary: rank–frequency (Zipf) plot")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return len(allc)


def fig_top_words(tokens_by_author, path, k=12):
    plt = _plt()
    authors = sorted(tokens_by_author)
    fig, axes = plt.subplots(1, len(authors), figsize=(3.2 * len(authors), 4), squeeze=False)
    for ax, a in zip(axes[0], authors, strict=True):
        top = Counter(tokens_by_author[a]).most_common(k)[::-1]
        ax.barh([ar(w) for w, _ in top], [n for _, n in top])
        ax.set_title(a, fontsize=10)
    fig.suptitle("4. Most frequent content words per author (stop-words removed)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def quality_table(df) -> pd.DataFrame:
    rows = []
    for a, g in df.groupby("author"):
        words = g["n_words"].sum()
        text = "\n".join(g["text"])
        letters = max(1, sum(ch.isalpha() for ch in text))
        rows.append({
            "author": a,
            "diacritic_density": len(DIACRITICS.findall(text)) / letters,
            "punct_per_100w": len(PUNCT.findall(text)) / words * 100,
            "dialogue_marks_per_100w": len(DIALOGUE.findall(text)) / words * 100,
            "short_passages_pct": float((g["n_words"] < 80).mean() * 100),
            "duplicate_texts": int(g["text"].duplicated().sum()),
        })
    return pd.DataFrame(rows)


def fig_quality(q, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, col, title in zip(
        axes,
        ["diacritic_density", "punct_per_100w", "dialogue_marks_per_100w"],
        ["diacritized letters (share)", "punctuation / 100 words", "dialogue marks / 100 words"],
        strict=True,
    ):
        ax.bar(q["author"], q[col])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("5. Data quality & surface style per author")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mattr(tokens: list[str], window: int = 500) -> float:
    """Moving-window type/token ratio (length-robust lexical richness)."""
    if len(tokens) < window:
        return len(set(tokens)) / max(1, len(tokens))
    return float(np.mean([len(set(tokens[i:i + window])) / window for i in range(0, len(tokens) - window + 1, window)]))


def fig_richness(tokens_by_author, path):
    plt = _plt()
    authors = sorted(tokens_by_author)
    vals = [mattr(tokens_by_author[a]) for a in authors]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(authors, vals)
    ax.set_ylabel("type/token ratio (500-token windows)")
    ax.set_title("6. Lexical richness per author")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return dict(zip(authors, vals, strict=True))


def run_eda(df: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_all = _tokens(df, "tokens")
    tokens_content = _tokens(df, "no_stopwords")
    fig_length(df, out_dir / "01_length_by_author.png")
    fig_class_distribution(df, out_dir / "02_class_distribution.png")
    vocab = fig_zipf(tokens_all, out_dir / "03_zipf.png")
    fig_top_words(tokens_content, out_dir / "04_top_words.png")
    q = quality_table(df)
    fig_quality(q, out_dir / "05_quality_and_style.png")
    richness = fig_richness(tokens_all, out_dir / "06_lexical_richness.png")
    stats = {
        **summary(df),
        "vocabulary_size": vocab,
        "tokens": int(sum(len(t) for t in tokens_all.values())),
        "lexical_richness": richness,
        "quality": q.round(4).to_dict(orient="records"),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats
