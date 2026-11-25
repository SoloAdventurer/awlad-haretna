"""Open-set attribution: answer "unknown author" when no known author fits well enough.

The closed-set experiments (E1-E6) only ever show the classifier passages by one of the known authors,
so it always has a correct answer to pick. Real use is different: a user can paste a passage by someone
else entirely. A closed-set classifier must still name one of the three authors.

The rejection rule is the simplest one that works with any model here:

    confidence = probability of the top author          (accept if confidence >= threshold)

The threshold is chosen on VALIDATION passages of the known authors only, so that a fixed share of
them (default 95%) is still accepted. It is never tuned on the unknown-author passages it is tested on.

Two ways to test it:
  * leave-one-author-out (LOAO): train on two authors, treat the third as the unknown author. Needs no
    extra data, but the model only knows two authors, which makes the task a little easier to fool.
  * external unknown authors: books by other writers (`awlad-haretna dataset --unknown ...`) that the
    model has never seen. This is the realistic test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from .evaluate import predict_scores
from .experiments import Spec, build_pipeline, md_table

UNKNOWN = "unknown"
KEEP_GRID = (1.0, 0.99, 0.95, 0.90, 0.80, 0.70, 0.50)
DEFAULT_KEEP = 0.95
DEFAULT_SPEC = ("tfidf_char", "raw", "lr")


# ---------------------------------------------------------------- scoring
def score_passages(pipe, texts) -> tuple[np.ndarray, np.ndarray]:
    """→ (predicted author, confidence = probability of that author)."""
    classes, P = predict_scores(pipe, list(texts))
    return classes[P.argmax(axis=1)], P.max(axis=1)


def pick_threshold(known_conf, keep: float = DEFAULT_KEEP) -> float:
    """Largest threshold that still accepts `keep` of the known-author confidences."""
    return float(np.quantile(np.asarray(known_conf, dtype=float), 1.0 - keep))


def decide(pred, conf, threshold: float) -> np.ndarray:
    """Predicted author, or UNKNOWN where confidence < threshold."""
    pred = np.asarray(pred, dtype=object)
    return np.where(np.asarray(conf) >= threshold, pred, UNKNOWN)


def open_set_metrics(known_true, known_pred, known_conf, unk_pred, unk_conf, threshold: float) -> dict:
    """Metrics for one threshold. Known authors and 'unknown' form one multi-class problem."""
    known_true, known_pred = np.asarray(known_true, dtype=object), np.asarray(known_pred, dtype=object)
    k_dec, u_dec = decide(known_pred, known_conf, threshold), decide(unk_pred, unk_conf, threshold)
    accepted = k_dec != UNKNOWN
    y_true = np.concatenate([known_true, np.full(len(u_dec), UNKNOWN, dtype=object)])
    y_pred = np.concatenate([k_dec, u_dec])
    labels = sorted(set(known_true)) + [UNKNOWN]
    return {
        "threshold": round(float(threshold), 4),
        "known_accepted": float(accepted.mean()),
        "known_acc_if_accepted": float((k_dec[accepted] == known_true[accepted]).mean()) if accepted.any() else 0.0,
        "unknown_rejected": float((u_dec == UNKNOWN).mean()) if len(u_dec) else float("nan"),
        "open_set_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def auroc(known_conf, unk_conf) -> float:
    """How well confidence alone separates known from unknown passages (0.5 = chance, 1 = perfect)."""
    if len(known_conf) == 0 or len(unk_conf) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(known_conf)), np.ones(len(unk_conf))]
    return float(roc_auc_score(y, -np.r_[known_conf, unk_conf]))


def sweep(known_val_conf, known_true, known_pred, known_conf, unk_pred, unk_conf, keeps=KEEP_GRID) -> pd.DataFrame:
    rows = []
    for keep in keeps:
        thr = pick_threshold(known_val_conf, keep)
        rows.append({"keep_known_val": keep, **open_set_metrics(known_true, known_pred, known_conf, unk_pred, unk_conf, thr)})
    return pd.DataFrame(rows)


def parse_spec(name: str) -> Spec:
    """'tfidf_char / raw / lr' (as written in best_config.json) → Spec."""
    parts = [p.strip() for p in name.split("[")[0].split("/")]
    if len(parts) != 3 or parts[0].startswith("transformer"):
        raise ValueError(f"cannot rebuild {name!r}; pass --representation/--preprocess/--model")
    return Spec("open-set", parts[0], parts[2], parts[1])


def default_spec(reports_dir: Path | None = None) -> Spec:
    """The best configuration from the experiment suite, else the usual winner (char TF-IDF + LR)."""
    if reports_dir:
        f = Path(reports_dir) / "results" / "best_config.json"
        if f.exists():
            try:
                return parse_spec(json.loads(f.read_text(encoding="utf-8"))["config"])
            except (ValueError, KeyError):
                pass
    return Spec("open-set", DEFAULT_SPEC[0], DEFAULT_SPEC[2], DEFAULT_SPEC[1])


# ------------------------------------------------------------ experiments
def _fit(spec: Spec, train: pd.DataFrame, cache_dir=None):
    pipe = build_pipeline(spec, cache_dir)
    pipe.fit(train["text"].tolist(), train["author"].tolist())
    return pipe


def _sample(d: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return d if len(d) <= n else d.sample(n, random_state=seed)


def leave_one_author_out(df: pd.DataFrame, spec: Spec, *, keep=DEFAULT_KEEP, cache_dir=None, seed=13,
                         log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each author in turn plays the unknown writer. → (one row per author, threshold sweep over all)."""
    authors = sorted(df["author"].unique())
    if len(authors) < 3:
        raise ValueError("leave-one-author-out needs at least 3 authors")
    rows, sweeps = [], []
    for unk in authors:
        known = [a for a in authors if a != unk]
        log(f"  · unknown author = {unk}; trained on {', '.join(known)}")
        tr = df[(df.split == "train") & df.author.isin(known)]
        val = df[(df.split == "val") & df.author.isin(known)]
        te = df[(df.split == "test") & df.author.isin(known)]
        unk_d = _sample(df[(df.author == unk) & df.split.isin(["val", "test"])], len(te), seed)
        pipe = _fit(spec, tr, cache_dir)
        _, vc = score_passages(pipe, val["text"])
        kp, kc = score_passages(pipe, te["text"])
        up, uc = score_passages(pipe, unk_d["text"])
        thr = pick_threshold(vc, keep)
        m = open_set_metrics(te["author"], kp, kc, up, uc, thr)
        rows.append({"unknown_author": unk, "known_authors": "+".join(known), "n_known": len(te), "n_unknown": len(unk_d),
                     "auroc": auroc(kc, uc), **m})
        s = sweep(vc, te["author"], kp, kc, up, uc)
        s.insert(0, "unknown_author", unk)
        sweeps.append(s)
    return pd.DataFrame(rows), pd.concat(sweeps, ignore_index=True)


def external_unknown(df: pd.DataFrame, unknown: pd.DataFrame, spec: Spec, *, keep=DEFAULT_KEEP, cache_dir=None,
                     seed=13, log=print) -> dict:
    """Train on the real train split, then test on authors the model has never seen."""
    tr, val, te = (df[df.split == s] for s in ("train", "val", "test"))
    log(f"  · full model {spec.name}; {unknown['author'].nunique()} unknown author(s), {len(unknown)} passages")
    t0 = time.time()
    pipe = _fit(spec, tr, cache_dir)
    _, vc = score_passages(pipe, val["text"])
    kp, kc = score_passages(pipe, te["text"])
    unk = _sample(unknown, len(te), seed)
    up, uc = score_passages(pipe, unk["text"])
    thr = pick_threshold(vc, keep)
    overall = {"auroc": auroc(kc, uc), "n_known": len(te), "n_unknown": len(unk), **open_set_metrics(te["author"], kp, kc, up, uc, thr)}
    per_author = []
    for a, g in unk.assign(pred=up, conf=uc).groupby("author"):
        per_author.append({"unknown_author": a, "n": len(g), "rejected": float((g["conf"] < thr).mean()),
                           "most_confused_with": g.loc[g["conf"] >= thr, "pred"].mode().iloc[0] if (g["conf"] >= thr).any() else "-",
                           "mean_confidence": float(g["conf"].mean())})
    return {"threshold": thr, "keep": keep, "overall": overall, "per_author": pd.DataFrame(per_author),
            "sweep": sweep(vc, te["author"], kp, kc, up, uc), "known_conf_mean": float(np.mean(kc)),
            "unknown_conf_mean": float(np.mean(uc)), "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------- report
def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "-" if pd.isna(x) else f"{x:.3f}")
    return out


def write_report(out_dir: Path, spec: Spec, *, loao: tuple | None, ext: dict | None, keep: float) -> dict:
    out_dir = Path(out_dir)
    res = out_dir / "results"
    res.mkdir(parents=True, exist_ok=True)
    parts = [
        "# Open-set attribution: saying \"unknown author\"\n",
        f"Model: `{spec.name}`. Rule: answer *unknown* when the top author's probability is below a threshold. "
        f"The threshold is set on **validation passages of the known authors** so that {keep:.0%} of them are still "
        "accepted; it is never tuned on the unknown passages used for testing.\n",
        "Columns: **known accepted** = known-author test passages that get an answer; **acc if accepted** = how often "
        "that answer is right; **unknown rejected** = passages by other writers correctly answered \"unknown\"; "
        "**open-set F1** = macro-F1 over the known authors plus an *unknown* class; **AUROC** = how well "
        "confidence alone separates known from unknown (0.5 = chance).\n",
    ]
    info: dict = {"config": spec.name, "keep": keep, "score": "max_prob"}
    if loao is not None:
        rows, sw = loao
        rows.to_csv(res / "open_set_loao.csv", index=False)
        sw.to_csv(res / "open_set_loao_sweep.csv", index=False)
        mean = rows[["auroc", "known_accepted", "unknown_rejected", "open_set_f1"]].mean()
        parts += [
            "## 1 · Leave-one-author-out (no extra data)\n",
            "Train on two authors; the third author is the unknown writer. Only two authors are known, so this is a "
            "lower bound on how hard the real task is.\n",
            md_table(_fmt(rows.drop(columns=["threshold"]))), "",
            f"Average over the three runs: AUROC {mean['auroc']:.3f}, known accepted {mean['known_accepted']:.3f}, "
            f"unknown rejected {mean['unknown_rejected']:.3f}, open-set F1 {mean['open_set_f1']:.3f}.\n",
            "### Threshold sweep (mean over runs)\n",
            md_table(_fmt(sw.drop(columns=["unknown_author", "threshold"]).groupby("keep_known_val", as_index=False).mean())), "",
        ]
        info["loao"] = {k: round(float(v), 4) for k, v in mean.items()}
    if ext is not None:
        ext["per_author"].to_csv(res / "open_set_external_authors.csv", index=False)
        ext["sweep"].to_csv(res / "open_set_external_sweep.csv", index=False)
        o = ext["overall"]
        parts += [
            "## 2 · Authors the model has never seen\n",
            f"Threshold {ext['threshold']:.3f} (keeps {keep:.0%} of known validation passages). "
            f"Mean confidence: known test {ext['known_conf_mean']:.3f} vs unknown {ext['unknown_conf_mean']:.3f}.\n",
            md_table(_fmt(pd.DataFrame([o]))), "",
            "### Per unknown author\n", md_table(_fmt(ext["per_author"])), "",
            "### Threshold sweep\n", md_table(_fmt(ext["sweep"].drop(columns=["threshold"]))), "",
        ]
        info["external"] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in o.items()}
    deploy = ext["threshold"] if ext is not None else None
    if deploy is not None:
        info["threshold"] = round(deploy, 4)
    (out_dir / "OPEN_SET.md").write_text("\n".join(parts), encoding="utf-8")
    (res / "open_set.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def run_open_set(df: pd.DataFrame, out_dir: Path, *, unknown: pd.DataFrame | None = None, spec: Spec | None = None,
                 keep: float = DEFAULT_KEEP, cache_dir=None, log=print) -> dict:
    spec = spec or default_spec(out_dir)
    loao = leave_one_author_out(df, spec, keep=keep, cache_dir=cache_dir, log=log) if df["author"].nunique() >= 3 else None
    # The deployment threshold always comes from the full model, with or without external unknown data.
    ext = external_unknown(df, unknown, spec, keep=keep, cache_dir=cache_dir, log=log) if unknown is not None else None
    info = write_report(out_dir, spec, loao=loao, ext=ext, keep=keep)
    if "threshold" not in info:
        info["threshold"] = deployment_threshold(df, spec, keep, cache_dir)
        (Path(out_dir) / "results" / "open_set.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def deployment_threshold(df: pd.DataFrame, spec: Spec, keep: float = DEFAULT_KEEP, cache_dir=None) -> float:
    """Threshold for the final detector: fit on train books, keep `keep` of known validation passages."""
    pipe = _fit(spec, df[df.split == "train"], cache_dir)
    _, vc = score_passages(pipe, df[df.split == "val"]["text"])
    return round(pick_threshold(vc, keep), 4)
