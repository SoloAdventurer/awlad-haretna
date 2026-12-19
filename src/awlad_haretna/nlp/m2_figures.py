"""Milestone 2 result charts (shared by the notebook and the report builder).

Every function reads the results produced by `Suite` (`all_results.csv` schema) and writes one PNG.
Author labels are English, so no Arabic shaping is needed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

NAMES = {"hakim": "al-Hakim", "mahfouz": "Mahfouz", "taha_hussein": "Taha Hussein", "manfaluti": "al-Manfaluti",
         "gibran": "Gibran", "aqqad": "al-Aqqad", "rafii": "al-Rafii", "mazini": "al-Mazini", "haykal": "Haykal",
         "ahmad_amin": "Ahmad Amin"}
AUTHORS = sorted(NAMES)
BLUE, GREY, ORANGE = "#2a6f97", "#9aa5b1", "#d1495b"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})


def short(config: str) -> str:
    """Readable labels for the long pretrained-model names."""
    return (config.replace("sbert:intfloat/multilingual-e5-base", "e5-base")
            .replace("transformer:bert-base-arabic-camelbert-msa", "CAMeLBERT-msa"))


def _floor(*values, step: float = 0.05, pad: float = 0.03) -> float:
    """Lower axis limit just below the smallest plotted value, so the charts fit any score range."""
    lo = min(float(np.nanmin(v)) for v in values)
    return max(0.0, np.floor((lo - pad) / step) * step)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _pairs(res: pd.DataFrame, exp: str) -> pd.DataFrame:
    """One row per configuration of an experiment: val F1 next to the test metrics."""
    d = res[res["experiment"] == exp]
    v = d[d["split"] == "val"].set_index("config")["f1_macro"].rename("val_f1")
    t = d[d["split"] == "test"].set_index("config")
    return t.join(v, how="inner").reset_index()


def model_comparison(res: pd.DataFrame, out: Path, best: str | None = None) -> Path:
    t = _pairs(res, "E6")
    if best and best not in set(t["config"]):  # the overall winner may come from another experiment
        for exp in res["experiment"].unique():
            b = _pairs(res, exp)
            if best in set(b["config"]):
                t = pd.concat([t, b[b["config"] == best]])
                break
    t = t.sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(t) + 1.2))
    colors = [ORANGE if c == best else (GREY if "majority" in c else BLUE) for c in t["config"]]
    err = np.vstack([t["f1_macro"] - t["f1_ci_lo"], t["f1_ci_hi"] - t["f1_macro"]])
    ax.barh([short(c) for c in t["config"]], t["f1_macro"], xerr=err, color=colors, capsize=2)
    for y, (v, hi) in enumerate(zip(t["f1_macro"], t["f1_ci_hi"], strict=True)):
        ax.text(hi + 0.01, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("test macro-F1 (bars: 95% bootstrap CI)")
    ax.set_title("Model comparison, held-out test books (red = selected)", fontsize=10)
    return _save(fig, out)


def confusion(preds: pd.DataFrame, out: Path, title: str) -> Path:
    labels = [a for a in AUTHORS if a in set(preds["y_true"]) | set(preds["y_pred"])]
    n = len(labels)
    cm = confusion_matrix(preds["y_true"], preds["y_pred"], labels=labels)
    fig, ax = plt.subplots(figsize=(1.6 + 0.5 * n, 1.2 + 0.45 * n))
    ax.imshow(cm, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8 if n > 5 else 10,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ticks = [NAMES.get(a, a) for a in labels]
    ax.set_xticks(range(n), ticks, rotation=45 if n > 5 else 0, ha="right" if n > 5 else "center")
    ax.set_yticks(range(n), ticks)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    return _save(fig, out)


def e4_curves(res: pd.DataFrame, out: Path) -> Path:
    d = res[(res["experiment"] == "E4")]
    length = d[d["split"].str.startswith("test (first") | (d["split"] == "test (full passage)")].copy()
    length["words"] = length["split"].str.extract(r"first (\d+)").astype(float).fillna(150)[0]
    length = length.sort_values("words")
    size = d[d["split"].str.startswith("test (train=")].copy()
    size["pct"] = size["split"].str.extract(r"train=(\d+)").astype(float)[0]
    full = length[length["words"] == 150]
    if not full.empty:
        size = pd.concat([size, full.assign(pct=100.0)])
    size = size.sort_values("pct")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, x, df, lab in ((axes[0], "words", length, "words per test passage (150 = full)"),
                           (axes[1], "pct", size, "% of training passages used")):
        ax.plot(df[x], df["f1_macro"], marker="o", color=BLUE)
        ax.fill_between(df[x], df["f1_ci_lo"], df["f1_ci_hi"], color=BLUE, alpha=0.15)
        for a, b in zip(df[x], df["f1_macro"], strict=True):
            ax.annotate(f"{b:.3f}", (a, b), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xlabel(lab)
        ax.set_ylabel("test macro-F1")
        ax.set_ylim(_floor(length["f1_ci_lo"], size["f1_ci_lo"]), 1.0)
    axes[0].set_title("E4a · passage length")
    axes[1].set_title("E4b · training-set size")
    return _save(fig, out)


def e5_curves(res: pd.DataFrame, out: Path) -> Path:
    t = _pairs(res, "E5")
    c = t[t["config"].str.contains(r"\[C=")].copy()
    c["C"] = c["config"].str.extract(r"C=([\d.]+)").astype(float)[0]
    c = c.sort_values("C")
    ng = t[t["config"].str.contains("n-grams")].copy()
    ng["range"] = ng["config"].str.extract(r"=\((\d+, \d+)\)")[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, x, df in ((axes[0], "C", c), (axes[1], "range", ng)):
        ax.plot(df[x].astype(str) if x == "range" else df[x], df["val_f1"], marker="o", label="validation", color=GREY)
        ax.plot(df[x].astype(str) if x == "range" else df[x], df["f1_macro"], marker="s", label="test", color=BLUE)
        ax.set_ylim(_floor(t["val_f1"], t["f1_macro"]), 1.0)
        ax.set_ylabel("macro-F1")
        ax.legend(fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("regularisation C (log scale)")
    axes[1].set_xlabel("character n-gram range")
    axes[0].set_title("E5a · logistic-regression C")
    axes[1].set_title("E5b · n-gram range")
    return _save(fig, out)


def e2_bars(res: pd.DataFrame, out: Path) -> Path:
    t = _pairs(res, "E2")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["val_f1"], 0.4, label="validation", color=GREY)
    ax.bar(x + 0.2, t["f1_macro"], 0.4, label="test", color=BLUE)
    ax.set_xticks(x, [c.rsplit(" / ", 1)[0] for c in t["config"]], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(_floor(t["val_f1"], t["f1_macro"]), 1.0)
    ax.set_ylabel("macro-F1")
    ax.set_title("E2 · preprocessing presets (logistic regression)")
    ax.legend(fontsize=8)
    return _save(fig, out)


def e1_bars(res: pd.DataFrame, out: Path) -> Path:
    t = _pairs(res, "E1").sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1))
    err = np.vstack([t["f1_macro"] - t["f1_ci_lo"], t["f1_ci_hi"] - t["f1_macro"]])
    ax.barh([short(r) for r in t["representation"]], t["f1_macro"], xerr=err, color=BLUE, capsize=2)
    for y, (v, hi) in enumerate(zip(t["f1_macro"], t["f1_ci_hi"], strict=True)):
        ax.text(hi + 0.006, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(_floor(t["f1_ci_lo"]), 1.05)
    ax.set_xlabel("test macro-F1")
    ax.set_title("E1 · text representations (logistic regression)")
    return _save(fig, out)


def e3_bars(res: pd.DataFrame, out: Path) -> Path:
    d = res[res["experiment"] == "E3"].copy()
    d["rep"] = d["config"].str.split(" / ").str[0]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    reps = list(dict.fromkeys(d["rep"]))
    x = np.arange(len(reps))
    for k, (split, col) in enumerate((("test (held-out books)", BLUE), ("test (random passages)", ORANGE))):
        vals = [float(d[(d["rep"] == r) & (d["split"] == split)]["f1_macro"].iloc[0]) for r in reps]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=split.removeprefix("test (").removesuffix(")"), color=col)
        for xi, v in zip(x, vals, strict=True):
            ax.text(xi + (k - 0.5) * 0.38, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, reps)
    ax.set_ylim(_floor(d["f1_macro"]), 1.0)
    ax.set_ylabel("test macro-F1")
    ax.set_title("E3 · book-level vs random split")
    ax.legend(fontsize=8)
    return _save(fig, out)


def error_categories(manual: pd.DataFrame, out: Path) -> Path:
    c = manual["manual_category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(c) + 1))
    ax.barh(c.index, c.values, color=BLUE)
    for y, v in enumerate(c.values):
        ax.text(v + 0.1, y, str(v), va="center", fontsize=9)
    ax.set_xlabel("number of misclassified test passages")
    ax.set_title(f"Error categories (manual review of {len(manual)} errors)")
    return _save(fig, out)


def all_figures(res: pd.DataFrame, best_preds: pd.DataFrame, best: str, out_dir: Path,
                manual: pd.DataFrame | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    paths = [
        model_comparison(res, out_dir / "m2_model_comparison.png", best),
        confusion(best_preds, out_dir / "m2_confusion_best.png", f"Confusion matrix · {best}"),
        e1_bars(res, out_dir / "m2_e1_representations.png"),
        e2_bars(res, out_dir / "m2_e2_preprocessing.png"),
        e3_bars(res, out_dir / "m2_e3_leakage.png"),
        e4_curves(res, out_dir / "m2_e4_sensitivity.png"),
        e5_curves(res, out_dir / "m2_e5_hyperparameters.png"),
    ]
    if manual is not None and not manual.empty:
        paths.append(error_categories(manual, out_dir / "m2_error_categories.png"))
    return paths
