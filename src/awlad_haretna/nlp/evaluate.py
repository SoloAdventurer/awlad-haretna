"""Metrics (requirement 8): accuracy, macro precision / recall / F1, weighted F1, + bootstrap CI."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

METRIC_COLUMNS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def bootstrap_ci(y_true, y_pred, n_boot: int = 300, seed: int = 13) -> tuple[float, float]:
    """95% bootstrap interval for macro-F1 (resampling test passages)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def result_row(
    *, experiment, config, representation, preprocess, model, params, split,
    y_true, y_pred, n_train, fit_seconds, n_boot: int = 300,
) -> dict:
    """One line of the results table — shared by the sklearn suite and the transformer script."""
    lo, hi = bootstrap_ci(y_true, y_pred, n_boot)
    return {
        "experiment": experiment, "config": config, "representation": representation,
        "preprocess": preprocess, "model": model, "params": params, "split": split,
        **compute_metrics(y_true, y_pred),
        "f1_ci_lo": lo, "f1_ci_hi": hi,
        "n_eval": len(y_true), "n_train": n_train, "fit_seconds": round(fit_seconds, 1),
    }


def confusion(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)


def predict_scores(pipe, texts):
    """→ (classes, probability-like matrix). Works for models with or without predict_proba."""
    if hasattr(pipe, "predict_proba"):
        scores = pipe.predict_proba(texts)
    elif hasattr(pipe, "decision_function"):
        d = pipe.decision_function(texts)
        d = d.reshape(-1, 1) if d.ndim == 1 else d
        e = np.exp(d - d.max(axis=1, keepdims=True))
        scores = e / e.sum(axis=1, keepdims=True)
    else:
        pred = pipe.predict(texts)
        scores = (pipe.classes_[None, :] == np.asarray(pred)[:, None]).astype(float)
    return np.asarray(pipe.classes_), scores
