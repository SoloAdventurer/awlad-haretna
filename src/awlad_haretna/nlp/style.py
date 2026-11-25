"""The trained author classifier used by the demo and by the persona style-fidelity evaluation."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .experiments import Spec, build_pipeline

UNKNOWN = "unknown"


class StyleDetector:
    """Author classifier with an optional "unknown author" threshold (see openset.py)."""

    def __init__(self, pipeline, threshold: float | None = None):
        self.pipe = pipeline
        self.classes = [str(c) for c in pipeline.classes_]
        self.threshold = threshold

    def proba(self, text: str) -> dict[str, float]:
        from .evaluate import predict_scores

        _, P = predict_scores(self.pipe, [text])
        return dict(zip(self.classes, map(float, P[0]), strict=True))

    def identify(self, text: str) -> tuple[str, float, dict[str, float]]:
        """→ (author or "unknown", confidence of the top author, all probabilities)."""
        p = self.proba(text)
        top = max(p, key=p.get)
        if self.threshold is not None and p[top] < self.threshold:
            return UNKNOWN, p[top], p
        return top, p[top], p

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipe, "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path: Path) -> StyleDetector:
        obj = joblib.load(path)
        if isinstance(obj, dict):  # current format
            return cls(obj["pipeline"], obj.get("threshold"))
        return cls(obj)  # older files: a bare pipeline, no threshold


def train_style_detector(df: pd.DataFrame, representation="tfidf_char", model="lr", cache_dir=None,
                         preprocess: str | None = None, keep: float | None = None) -> StyleDetector:
    """Fit on ALL labelled passages (the evaluated numbers come from the experiment suite, not from this).

    With `keep`, an "unknown author" threshold is calibrated first: fit on the train books only and keep
    that share of the known-author VALIDATION passages (see openset.py).
    """
    spec = Spec("final", representation, model, preprocess)
    threshold = None
    if keep is not None:
        from .openset import deployment_threshold

        threshold = deployment_threshold(df, spec, keep, cache_dir)
    pipe = build_pipeline(spec, cache_dir)
    pipe.fit(df["text"].tolist(), df["author"].tolist())
    return StyleDetector(pipe, threshold)
