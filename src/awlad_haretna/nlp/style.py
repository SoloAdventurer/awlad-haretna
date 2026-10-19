"""The trained author classifier used by the demo and by the persona style-fidelity evaluation."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .experiments import Spec, build_pipeline


class StyleDetector:
    def __init__(self, pipeline):
        self.pipe = pipeline
        self.classes = [str(c) for c in pipeline.classes_]

    def proba(self, text: str) -> dict[str, float]:
        from .evaluate import predict_scores

        _, P = predict_scores(self.pipe, [text])
        return dict(zip(self.classes, map(float, P[0]), strict=True))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, path)

    @classmethod
    def load(cls, path: Path) -> StyleDetector:
        return cls(joblib.load(path))


def train_style_detector(df: pd.DataFrame, representation="tfidf_char", model="lr", cache_dir=None) -> StyleDetector:
    """Fit on ALL labelled passages (the evaluated numbers come from the experiment suite, not from this)."""
    pipe = build_pipeline(Spec("final", representation, model), cache_dir)
    pipe.fit(df["text"].tolist(), df["author"].tolist())
    return StyleDetector(pipe)
