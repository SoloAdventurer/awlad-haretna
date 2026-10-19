"""Error analysis (requirement 10): list failures, tag them automatically, leave room for manual review.

The automatic tags are cheap heuristics meant to *start* the analysis. Read the examples and fill the
`manual_category` column in reports/error_analysis.csv — the report then summarises your categories.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .eda import DIALOGUE
from .preprocess import PRESETS, preprocess

SPEECH_VERBS = {"قال", "قالت", "قالوا", "سال", "اجاب", "صاح", "همس", "تمتم", "هتف", "تساءل"}
MIN_EXAMPLES = 20

TAXONOMY = """\
Suggested manual categories (add your own):
- **topic / genre confusion** – the passage is about something typical of another author (e.g. politics, religion, rural life)
- **dialogue / colloquial** – mostly speech; style is flattened or dialect words appear
- **short or low-information** – too little text to carry style
- **shared register** – formal or archaic MSA that several authors use alike
- **narrative description** – generic scene-setting with no stylistic markers
- **book-specific** – the book's own vocabulary/characters pull toward another author
- **label or text noise** – editor's note, foreword, quotation from another writer, OCR/EPUB artefact
"""


def dialogue_density(text: str) -> float:
    words = max(1, len(text.split()))
    marks = len(DIALOGUE.findall(text))
    speech = sum(t in SPEECH_VERBS for t in preprocess(text, PRESETS["tokens"]).split())
    return (marks + speech) / words * 100


def analyze(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    d = preds.merge(df[["id", "text", "n_words", "book_id", "title", "split"]], on="id", how="left")
    d["correct"] = d["y_true"] == d["y_pred"]
    d["dialogue_density"] = d["text"].map(dialogue_density)
    med_len, dlg_hi = d["n_words"].median(), d["dialogue_density"].quantile(0.75)

    def tag(r) -> str:
        if r["n_words"] < 0.6 * med_len:
            return "short passage"
        if r["dialogue_density"] >= max(dlg_hi, 1.0):
            return "dialogue-heavy"
        if r["confidence"] >= 0.7:
            return "confident error (topic/genre confound?)"
        if r["margin"] < 0.15:
            return "ambiguous (authors nearly tied)"
        return "other"

    d["auto_category"] = [tag(r) for _, r in d.iterrows()]
    return d


def _preview(text: str, n: int = 100) -> str:
    return re.sub(r"\s+", " ", text)[:n].replace("|", "/")


def write_report(test_preds: pd.DataFrame, df: pd.DataFrame, out_dir: Path, val_preds=None) -> pd.DataFrame:
    d = analyze(test_preds, df)
    errors = d[~d["correct"]]
    note = ""
    if len(errors) < MIN_EXAMPLES and val_preds is not None:
        extra = analyze(val_preds, df)
        errors = pd.concat([errors, extra[~extra["correct"]]], ignore_index=True)
        note = (f"Only {int((~d['correct']).sum())} errors on the test books, so validation-book errors were "
                f"added to reach the {MIN_EXAMPLES}-case minimum.\n")
    errors = errors.sort_values("confidence", ascending=False).reset_index(drop=True)
    errors["manual_category"] = ""
    errors["notes"] = ""
    cols = ["id", "split", "y_true", "y_pred", "confidence", "margin", "n_words", "dialogue_density",
            "auto_category", "manual_category", "notes", "book_id", "title", "text"]
    errors[cols].to_csv(out_dir / "error_analysis.csv", index=False)  # contains text → git-ignored

    pairs = errors.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False).head(8)
    per_book = d.groupby(["y_true", "title"])["correct"].agg(["mean", "size"]).reset_index()
    per_book["error rate"] = (1 - per_book["mean"]).map(lambda x: f"{x:.0%}")
    cats = errors["auto_category"].value_counts()

    def table(headers, rows):
        out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
        out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        return "\n".join(out)

    lines = [
        "# Error analysis\n",
        f"Test passages: {len(d):,} · errors: {int((~d['correct']).sum())} "
        f"({(~d['correct']).mean():.1%}) · cases analysed below: {len(errors)}\n",
        note,
        "## Automatic categories\n",
        table(["category", "count", "share"], [(c, n, f"{n / len(errors):.0%}") for c, n in cats.items()]),
        "\n## Most frequent confusions (true → predicted)\n",
        table(["true author", "predicted", "count"], [(a, b, n) for (a, b), n in pairs.items()]),
        "\n## Error rate per test book\n",
        table(["author", "book", "passages", "error rate"],
              [(r.y_true, r.title, r["size"], r["error rate"]) for _, r in per_book.iterrows()]),
        "\n## Examples (most confident errors first)\n",
        "Excerpts are cut to 100 characters; the full text is in `error_analysis.csv` (git-ignored).\n",
        table(["id", "true → pred", "conf.", "words", "auto category", "excerpt"],
              [(r.id, f"{r.y_true} → {r.y_pred}", f"{r.confidence:.2f}", r.n_words, r.auto_category,
                _preview(r.text)) for r in errors.head(max(MIN_EXAMPLES, 25)).itertuples()]),
        "\n## Manual review\n",
        "Fill `manual_category` in `error_analysis.csv` for at least 20 rows, then summarise the categories "
        "and what they imply (more data? different features? label problems?) in the report.\n",
        TAXONOMY,
    ]
    (out_dir / "ERROR_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    return errors
