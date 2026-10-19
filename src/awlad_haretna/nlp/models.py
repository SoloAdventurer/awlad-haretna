"""Classifiers (requirement 6): a baseline, classical models, and a small neural model.

The 'advanced' approach — fine-tuning a pretrained Arabic transformer — lives in finetune.py
because it needs torch/GPU; its predictions are merged into the same comparison table.
"""
from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

MODELS = ("majority", "nb", "lr", "svm", "mlp")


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
        return MLPClassifier(
            hidden_layer_sizes=tuple(p.get("hidden", (256,))), early_stopping=True,
            max_iter=200, random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
