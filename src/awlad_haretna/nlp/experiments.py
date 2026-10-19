"""Experiment suite E1–E6 (requirements 6, 7, 8, 9) — every number in reports/RESULTS.md comes from here.

  E1  text representations        bow · tfidf-word · tfidf-char · word2vec · fastText · sentence-encoder
  E2  preprocessing ablation      raw → normalized → tokens → no stop-words → stems → function-words only
  E3  split protocol (leakage)    held-out BOOKS vs random passages (same train/test sizes)
  E4  sensitivity                 passage length at test time · amount of training data
  E5  hyper-parameters            regularization C · character n-gram range
  E6  model comparison            majority baseline · NB · LR · SVM · MLP (+ fine-tuned transformer)

Protocol: every configuration is trained on the TRAIN books, selected on the VAL books, and the final
numbers are reported on the held-out TEST books. The best configuration is chosen by VAL macro-F1 only.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .evaluate import METRIC_COLUMNS, predict_scores, result_row
from .models import make_classifier
from .preprocess import PRESETS, Preprocessor
from .representations import DEFAULT_PREPROCESS, SPARSE, base_name, make_representation

DEFAULT_SBERT = "intfloat/multilingual-e5-base"


@dataclass
class Spec:
    experiment: str
    representation: str
    model: str = "lr"
    preprocess: str | None = None
    rep_params: dict = field(default_factory=dict)
    model_params: dict = field(default_factory=dict)
    label: str = ""

    @property
    def prep(self) -> str:
        return self.preprocess or DEFAULT_PREPROCESS[base_name(self.representation)]

    @property
    def name(self) -> str:
        s = f"{self.representation} / {self.prep} / {self.model}"
        return f"{s} [{self.label}]" if self.label else s

    @property
    def key(self) -> tuple[str, str]:
        return (self.experiment, self.name)


def build_pipeline(spec: Spec, cache_dir=None) -> Pipeline:
    return Pipeline([
        ("prep", Preprocessor(spec.prep)),
        ("rep", make_representation(spec.representation, cache_dir=cache_dir, **spec.rep_params)),
        ("clf", make_classifier(spec.model, **spec.model_params)),
    ])


class Suite:
    def __init__(self, df: pd.DataFrame, *, sbert=(), cache_dir=None, fast=False, n_boot=300, seed=13, log=print):
        self.df = df.reset_index(drop=True)
        self.train, self.val, self.test = (self.df[self.df["split"] == s] for s in ("train", "val", "test"))
        for name, d in (("train", self.train), ("val", self.val), ("test", self.test)):
            if d.empty:
                raise ValueError(f"split '{name}' is empty — each author needs at least 3 books")
        self.sbert, self.cache_dir, self.fast = list(sbert), cache_dir, fast
        self.n_boot, self.seed, self.log = n_boot, seed, log
        self.rows: list[dict] = []
        self.specs: dict[tuple, Spec | None] = {}
        self.test_preds: dict[tuple, pd.DataFrame] = {}
        self.val_preds: dict[tuple, pd.DataFrame] = {}

    # ------------------------------------------------------------------ core
    def _rp(self, rep: str, **extra) -> dict:
        b, p = base_name(rep), {}
        if self.fast and b in SPARSE:
            p["max_features"] = 20_000
        if self.fast and b in {"w2v_avg", "fasttext_avg"}:
            p["epochs"] = 5
        return {**p, **extra}

    def _fit(self, spec: Spec, train: pd.DataFrame):
        pipe = build_pipeline(spec, self.cache_dir)
        t0 = time.time()
        pipe.fit(train["text"].tolist(), train["author"].tolist())
        return pipe, time.time() - t0

    def _score(self, spec, pipe, secs, n_train, evals, eligible):
        for split_name, d in evals.items():
            classes, P = predict_scores(pipe, d["text"].tolist())
            pred = classes[P.argmax(axis=1)]
            self.rows.append(result_row(
                experiment=spec.experiment, config=spec.name, representation=spec.representation,
                preprocess=spec.prep, model=spec.model,
                params=json.dumps({**spec.rep_params, **spec.model_params}, default=str),
                split=split_name, y_true=d["author"].values, y_pred=pred,
                n_train=n_train, fit_seconds=secs, n_boot=self.n_boot,
            ) | {"eligible": eligible})
            if eligible and split_name in ("val", "test"):
                srt = np.sort(P, axis=1)
                margin = srt[:, -1] - srt[:, -2] if P.shape[1] > 1 else np.ones(len(P))
                store = self.test_preds if split_name == "test" else self.val_preds
                store[spec.key] = pd.DataFrame({
                    "id": d["id"].values, "y_true": d["author"].values, "y_pred": pred,
                    "confidence": P.max(axis=1), "margin": margin,
                })
        if eligible:
            self.specs[spec.key] = spec

    def run(self, spec: Spec, *, train=None, evals=None, eligible=True):
        train = self.train if train is None else train
        evals = evals or {"val": self.val, "test": self.test}
        self.log(f"  · {spec.name}")
        try:
            pipe, secs = self._fit(spec, train)
        except Exception as err:  # a missing pretrained model must not kill the whole suite
            if base_name(spec.representation) != "sbert":
                raise
            self.log(f"    ⚠ skipped ({type(err).__name__}: {str(err)[:100]})")
            return None
        self._score(spec, pipe, secs, len(train), evals, eligible)
        return pipe

    # ------------------------------------------------------------ experiments
    def e1_representations(self):
        self.log("E1 · text representations (logistic regression)")
        reps = ["bow", "tfidf_word", "tfidf_char", "w2v_avg", "fasttext_avg"] + [f"sbert:{m}" for m in self.sbert]
        for r in reps:
            self.run(Spec("E1", r, "lr", rep_params=self._rp(r)))

    def e2_preprocessing(self):
        self.log("E2 · preprocessing ablation")
        presets = ["raw", "norm", "tokens", "no_stopwords", "function_words"] if self.fast else list(PRESETS)
        for p in presets:
            self.run(Spec("E2", "tfidf_word", "lr", preprocess=p, rep_params=self._rp("tfidf_word")))
        for p in ["raw", "norm", "tokens"]:
            self.run(Spec("E2", "tfidf_char", "lr", preprocess=p, rep_params=self._rp("tfidf_char")))

    def e3_split_protocol(self):
        self.log("E3 · leakage: held-out books vs random passages")
        tr, rest = train_test_split(
            self.df, train_size=len(self.train), stratify=self.df["author"], random_state=self.seed
        )
        te = rest.sample(n=min(len(self.test), len(rest)), random_state=self.seed)
        for r in ["tfidf_char", "tfidf_word"]:
            spec = Spec("E3", r, "lr", rep_params=self._rp(r))
            self.run(spec, evals={"test (held-out books)": self.test}, eligible=False)
            self.run(spec, train=tr, evals={"test (random passages)": te}, eligible=False)

    def e4_sensitivity(self):
        self.log("E4 · sensitivity: passage length, training-set size")
        spec = Spec("E4", "tfidf_char", "lr", rep_params=self._rp("tfidf_char"))
        pipe, secs = self._fit(spec, self.train)
        for k in (25, 50, 100, None):
            d = self.test.copy()
            if k:
                d["text"] = d["text"].map(lambda t, k=k: " ".join(t.split()[:k]))
            label = f"test (first {k} words)" if k else "test (full passage)"
            self._score(spec, pipe, secs, len(self.train), {label: d}, eligible=False)
        for frac in (0.1, 0.25, 0.5):
            sub = self.train.groupby("author", group_keys=False).sample(frac=frac, random_state=self.seed)
            pct = int(frac * 100)
            self.run(
                Spec("E4", "tfidf_char", "lr", rep_params=self._rp("tfidf_char"), label=f"train={pct}%"),
                train=sub, evals={f"test (train={pct}%)": self.test}, eligible=False,
            )

    def e5_hyperparameters(self):
        self.log("E5 · hyper-parameters")
        for C in ([1, 10] if self.fast else [0.1, 1, 10, 100]):
            self.run(Spec("E5", "tfidf_char", "lr", rep_params=self._rp("tfidf_char"),
                          model_params={"C": C}, label=f"C={C}"))
        for ng in ([(2, 4), (2, 5)] if self.fast else [(1, 3), (2, 4), (2, 5), (3, 6)]):
            self.run(Spec("E5", "tfidf_char", "lr", rep_params=self._rp("tfidf_char", ngram_range=ng),
                          label=f"char n-grams={ng}"))

    def e6_models(self):
        self.log("E6 · model comparison")
        self.run(Spec("E6", "tfidf_word", "majority"))
        reps = ["tfidf_char", "tfidf_word", "fasttext_avg"] + [f"sbert:{m}" for m in self.sbert]
        for r in reps:
            for m in ("nb", "lr", "svm", "mlp"):
                if m == "nb" and base_name(r) not in SPARSE:
                    continue
                rp = self._rp(r)
                if m == "mlp" and base_name(r) in SPARSE:  # 200k inputs × 256 hidden is needlessly huge
                    rp = {**rp, "max_features": 20_000}
                self.run(Spec("E6", r, m, rep_params=rp))

    def run_all(self, only=None):
        steps = {"e1": self.e1_representations, "e2": self.e2_preprocessing, "e3": self.e3_split_protocol,
                 "e4": self.e4_sensitivity, "e5": self.e5_hyperparameters, "e6": self.e6_models}
        for name, fn in steps.items():
            if not only or name in only:
                fn()

    def add_external(self, results_csv: Path, test_preds_csv: Path, val_preds_csv: Path | None = None):
        """Merge a model trained elsewhere (the fine-tuned transformer) into the comparison."""
        res = pd.read_csv(results_csv)
        res["eligible"] = True
        self.rows.extend(res.to_dict("records"))
        for config in res["config"].unique():
            key = (str(res.loc[res.config == config, "experiment"].iloc[0]), str(config))
            self.test_preds[key] = pd.read_csv(test_preds_csv)
            if val_preds_csv and Path(val_preds_csv).exists():
                self.val_preds[key] = pd.read_csv(val_preds_csv)
            self.specs[key] = None

    # --------------------------------------------------------------- results
    def results(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def best_key(self) -> tuple[str, str]:
        """Best configuration = highest macro-F1 on the VALIDATION books (never on test)."""
        res = self.results()
        val = res[res["split"] == "val"].set_index(["experiment", "config"])["f1_macro"]
        keys = [k for k in self.test_preds if k in val.index]
        if not keys:
            raise ValueError("no eligible configuration was evaluated")
        secs = res[res["split"] == "val"].set_index(["experiment", "config"])["fit_seconds"]
        # highest validation F1; exact ties go to the faster (simpler) model, never to test performance
        return max(keys, key=lambda k: (round(float(val.loc[k]), 4), -float(secs.loc[k])))

    def write_outputs(self, out_dir: Path) -> dict:
        res_dir = out_dir / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        res = self.results()
        res.to_csv(res_dir / "all_results.csv", index=False)
        best = self.best_key()
        self.test_preds[best].to_csv(res_dir / "best_predictions.csv", index=False)
        if best in self.val_preds:
            self.val_preds[best].to_csv(res_dir / "best_val_predictions.csv", index=False)
        info = {"experiment": best[0], "config": best[1]}
        (res_dir / "best_config.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "RESULTS.md").write_text(render_markdown(res, best, self.df), encoding="utf-8")
        return info


# ---------------------------------------------------------------- reporting
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _f(x) -> str:
    return f"{x:.3f}"


def _ci(r) -> str:
    return f"{_f(r['f1_macro'])} ({_f(r['f1_ci_lo'])}–{_f(r['f1_ci_hi'])})"


def _section(res: pd.DataFrame, exp: str) -> str:
    d = res[res["experiment"] == exp]
    if d.empty:
        return "_not run_\n"
    if set(d["split"]) >= {"val", "test"}:
        rows = []
        for config, g in d.groupby("config", sort=False):
            v, t = g[g["split"] == "val"], g[g["split"] == "test"]
            if v.empty or t.empty:
                continue
            t = t.iloc[0]
            rows.append({"configuration": config, "val F1": _f(v.iloc[0]["f1_macro"]),
                         "test acc": _f(t["accuracy"]), "test precision": _f(t["precision_macro"]),
                         "test recall": _f(t["recall_macro"]), "test F1 (95% CI)": _ci(t)})
        return md_table(pd.DataFrame(rows)) + "\n"
    rows = [{"configuration": r["config"], "evaluated on": r["split"], "acc": _f(r["accuracy"]),
             "precision": _f(r["precision_macro"]), "recall": _f(r["recall_macro"]), "F1 (95% CI)": _ci(r)}
            for _, r in d.iterrows()]
    return md_table(pd.DataFrame(rows)) + "\n"


def _lookup(res, exp, split, contains=None, config=None):
    d = res[(res["experiment"] == exp) & (res["split"] == split)]
    if config is not None:
        d = d[d["config"] == config]
    if contains is not None:
        d = d[d["config"].str.contains(contains, regex=False)]
    return None if d.empty else d.iloc[0]


def highlights(res: pd.DataFrame, best: tuple[str, str]) -> list[str]:
    out = []
    b = _lookup(res, best[0], "test", config=best[1])
    v = _lookup(res, best[0], "val", config=best[1])
    if b is not None and v is not None:
        out.append(f"**Best approach (chosen on validation books):** `{best[1]}` — val macro-F1 {_f(v['f1_macro'])}; "
                   f"held-out test accuracy {_f(b['accuracy'])}, macro-F1 {_ci(b)}.")
    e1 = res[(res["experiment"] == "E1") & (res["split"] == "test")].sort_values("f1_macro", ascending=False)
    if len(e1) >= 2:
        hi, lo = e1.iloc[0], e1.iloc[-1]
        out.append(f"**Representations (E1):** best `{hi['representation']}` (F1 {_f(hi['f1_macro'])}), "
                   f"weakest `{lo['representation']}` (F1 {_f(lo['f1_macro'])}).")
    a = _lookup(res, "E3", "test (held-out books)", contains="tfidf_char")
    r = _lookup(res, "E3", "test (random passages)", contains="tfidf_char")
    if a is not None and r is not None:
        out.append(f"**Leakage (E3):** a random passage split scores macro-F1 {_f(r['f1_macro'])} vs "
                   f"{_f(a['f1_macro'])} on held-out books — inflation of {r['f1_macro'] - a['f1_macro']:+.3f}.")
    e2 = res[(res["experiment"] == "E2") & (res["split"] == "test") & (res["representation"] == "tfidf_word")]
    if not e2.empty:
        top = e2.sort_values("f1_macro", ascending=False).iloc[0]
        fw = e2[e2["preprocess"] == "function_words"]
        s = f"**Preprocessing (E2, tf-idf words):** best preset `{top['preprocess']}` (F1 {_f(top['f1_macro'])})"
        if not fw.empty:
            s += f"; function words alone (style only, no content) reach F1 {_f(fw.iloc[0]['f1_macro'])}"
        out.append(s + ".")
    s25 = _lookup(res, "E4", "test (first 25 words)")
    sfull = _lookup(res, "E4", "test (full passage)")
    if s25 is not None and sfull is not None:
        out.append(f"**Length (E4):** macro-F1 falls from {_f(sfull['f1_macro'])} (full passage) to "
                   f"{_f(s25['f1_macro'])} with only the first 25 words.")
    return out


def render_markdown(res: pd.DataFrame, best: tuple[str, str], df: pd.DataFrame) -> str:
    n = {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")}
    elig = res[res.get("eligible", True).astype(bool)] if "eligible" in res else res
    tests = elig[elig["split"] == "test"]
    vals = elig[elig["split"] == "val"].set_index(["experiment", "config"])["f1_macro"]
    rows = []
    for _, t in tests.iterrows():
        k = (t["experiment"], t["config"])
        if k in vals.index:
            rows.append((float(vals.loc[k]), t, k))
    rows.sort(key=lambda x: -x[0])
    seen, unique = set(), []
    for v, t, k in rows:  # the same configuration can be run in several experiments; list it once
        if t["config"] not in seen:
            seen.add(t["config"])
            unique.append((v, t, k))
    rows = unique
    table = pd.DataFrame([{
        "rank": i + 1, "exp": t["experiment"], "configuration": ("★ " if t["config"] == best[1] else "") + t["config"],
        "val F1": _f(v), "test acc": _f(t["accuracy"]), "test precision": _f(t["precision_macro"]),
        "test recall": _f(t["recall_macro"]), "test F1 (95% CI)": _ci(t),
    } for i, (v, t, k) in enumerate(rows)])
    parts = [
        "# Results\n",
        f"Dataset: {len(df):,} passages · {df['author'].nunique()} authors · {df['book_id'].nunique()} books. "
        f"Split by whole book — train {n['train']:,} / val {n['val']:,} / test {n['test']:,} passages. "
        "Configurations are ranked by **validation** macro-F1; test numbers are reported once, after selection. "
        "Metrics are macro-averaged over authors; the interval is a 95% bootstrap over test passages.\n",
        "## Highlights\n", *[f"- {h}" for h in highlights(res, best)], "",
        "## Overall comparison (all models / configurations)\n", md_table(table), "",
        "## E1 · Text representations (logistic regression)\n", _section(res, "E1"),
        "## E2 · Preprocessing ablation\n", _section(res, "E2"),
        "## E3 · Leakage: held-out books vs random passage split\n", _section(res, "E3"),
        "## E4 · Sensitivity (passage length at test time, training-set size)\n", _section(res, "E4"),
        "## E5 · Hyper-parameters\n", _section(res, "E5"),
        "## E6 · Model comparison\n", _section(res, "E6"),
    ]
    return "\n".join(parts)


def run_suite(df, out_dir: Path, *, only=None, sbert=(), fast=False, cache_dir=None, n_boot=300, log=print) -> dict:
    suite = Suite(df, sbert=sbert, cache_dir=cache_dir, fast=fast, n_boot=n_boot, log=log)
    suite.run_all(only)
    res_dir = out_dir / "results"
    ext = res_dir / "transformer_results.csv"
    if ext.exists() and (res_dir / "transformer_predictions.csv").exists():
        log("  · merging fine-tuned transformer results")
        suite.add_external(ext, res_dir / "transformer_predictions.csv", res_dir / "transformer_val_predictions.csv")
    info = suite.write_outputs(out_dir)
    from .error_analysis import write_report

    write_report(suite.test_preds[suite.best_key()], suite.df, out_dir, val_preds=suite.val_preds.get(suite.best_key()))
    info["metrics"] = METRIC_COLUMNS
    return info
