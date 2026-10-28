"""Classifiers (requirement 6): a baseline, classical models, and a small neural model.

The 'advanced' approach — fine-tuning a pretrained Arabic transformer — lives in finetune.py
because it needs torch/GPU; its predictions are merged into the same comparison table.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

MODELS = ("majority", "nb", "lr", "svm", "mlp")


class _MLP(ClassifierMixin, BaseEstimator):
    """MLP that accepts string labels.

    scikit-learn 1.6 crashes in `early_stopping` scoring when labels are strings, so the
    network is trained on integer codes and the original labels are restored on the way out.
    """

    def __init__(self, hidden_layer_sizes=(256,), max_iter=200, random_state=13):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        enc = LabelEncoder().fit(y)
        self.net_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes, early_stopping=True,
            max_iter=self.max_iter, random_state=self.random_state,
        ).fit(X, enc.transform(y))
        self.classes_ = enc.classes_
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.net_.predict(X)]


def make_classifier(name: str, seed: int = 13, **p):
    if name == "majority":  # baseline: always predict the most frequent author
        return DummyClassifier(strategy="most_frequent")
    if name == "nb":  # needs non-negative features → bow / tf-idf only
        return MultinomialNB(alpha=p.get("alpha", 0.1))
    if name == "lr":
        return LogisticRegression(C=p.get("C", 10.0), max_iter=2000, class_weight="balanced")
    if name == "svm":
        return LinearSVC(C=p.get("C", 1.0), class_weight="balanced")
    if name == "mlp":
        return _MLP(hidden_layer_sizes=tuple(p.get("hidden", (256,))), max_iter=200, random_state=seed)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
