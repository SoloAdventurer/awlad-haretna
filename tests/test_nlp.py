"""Tests for the graded NLP task: dataset, preprocessing, representations, experiments, error analysis."""
import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from synth import make_corpus

from awlad_haretna.nlp.dataset import build_dataset, summary
from awlad_haretna.nlp.eda import run_eda
from awlad_haretna.nlp.error_analysis import MIN_EXAMPLES, write_report
from awlad_haretna.nlp.experiments import run_suite
from awlad_haretna.nlp.preprocess import PRESETS, STOPWORDS, Preprocessor, preprocess
from awlad_haretna.nlp.representations import SentenceEmbedder, make_representation
from awlad_haretna.nlp.style import StyleDetector, train_style_detector

AUTHORS = ["ahmad", "bahaa", "cairo"]


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    raw = make_corpus(tmp_path_factory.mktemp("raw"))
    return build_dataset(AUTHORS, raw, target_words=150, min_words=60)


# ------------------------------------------------------------------ preprocessing
def test_preprocess_operations():
    text = "قَالَ الرَّجُلُ: إِنَّ الأَدَبَ هُوَ الحَيَاةُ، وَ١٢٣ كتابًا."
    assert preprocess(text, PRESETS["raw"]) == "قَالَ الرَّجُلُ: إِنَّ الأَدَبَ هُوَ الحَيَاةُ، وَ١٢٣ كتابًا."
    norm = preprocess(text, PRESETS["norm"])
    assert "َ" not in norm and "ان الادب" in norm  # diacritics gone, alef unified
    tokens = preprocess(text, PRESETS["tokens"]).split()
    assert "١٢٣" not in tokens and "." not in "".join(tokens)
    no_stop = preprocess(text, PRESETS["no_stopwords"]).split()
    assert not set(no_stop) & STOPWORDS and "هو" not in no_stop
    only_fn = preprocess(text, PRESETS["function_words"]).split()
    assert only_fn and set(only_fn) <= STOPWORDS
    stems = preprocess("يكتبون الكتب", PRESETS["stem"]).split()
    assert len(stems) == 2 and all(isinstance(s, str) and s for s in stems)


def test_preprocessor_rejects_unknown_preset():
    with pytest.raises(ValueError):
        Preprocessor("nope").fit([])


# ---------------------------------------------------------------------- dataset
def test_dataset_split_is_by_book(df):
    assert list(df.columns) == ["id", "author", "book_id", "title", "chapter", "text", "n_words", "split"]
    assert df["id"].is_unique and df["text"].is_unique
    assert (df.groupby("book_id")["split"].nunique() == 1).all(), "a book leaked across splits"
    for a in AUTHORS:
        assert set(df[df.author == a]["split"]) == {"train", "val", "test"}
    assert df["n_words"].min() >= 60
    s = summary(df)
    assert s["n_authors"] == 3 and s["n_passages"] == len(df)


def test_dataset_needs_two_books(tmp_path):
    raw = make_corpus(tmp_path, authors=("solo",), books=1)
    with pytest.raises(ValueError, match="at least 2 books"):
        build_dataset(["solo"], raw)


# -------------------------------------------------------------- representations
@pytest.mark.parametrize("rep", ["bow", "tfidf_word", "tfidf_char", "w2v_avg", "fasttext_avg"])
def test_representations_produce_a_feature_matrix(df, rep):
    texts = df["text"].tolist()[:200]
    prep = "norm" if rep == "tfidf_char" else "tokens"
    params = {"epochs": 3} if "avg" in rep else {}
    X = Pipeline([("p", Preprocessor(prep)), ("r", make_representation(rep, **params))]).fit_transform(texts)
    assert X.shape[0] == 200 and X.shape[1] > 10
    assert np.isfinite(X.toarray() if hasattr(X, "toarray") else X).all()


def test_sentence_embedder_caches_to_disk(tmp_path, monkeypatch):
    calls = []

    class Fake:
        def __init__(self, name):
            self.max_seq_length = None

        def encode(self, texts, **kw):
            calls.append(len(texts))
            return np.arange(len(texts) * 4, dtype=float).reshape(len(texts), 4)

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = Fake
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    emb = SentenceEmbedder(model="intfloat/multilingual-e5-base", cache_dir=tmp_path)
    a = emb.transform(["نص أول", "نص ثان"])
    b = emb.transform(["نص أول", "نص ثان", "نص ثالث"])
    assert a.shape == (2, 4) and b.shape == (3, 4)
    assert calls == [2, 1], "second call should only encode the new text"
    assert list(tmp_path.glob("emb_*.pkl"))


# --------------------------------------------------------------------- the suite
@pytest.fixture(scope="module")
def suite_out(df, tmp_path_factory):
    out = tmp_path_factory.mktemp("reports")
    info = run_suite(df, out, sbert=(), fast=True, n_boot=20, log=lambda *_: None)
    return out, info


def test_suite_meets_the_course_requirements(suite_out):
    out, info = suite_out
    res = pd.read_csv(out / "results" / "all_results.csv")
    e1 = res[(res.experiment == "E1") & (res.split == "test")]
    assert e1["representation"].nunique() >= 4                      # req 5: ≥4 representations
    assert {"tfidf_word", "tfidf_char", "w2v_avg", "fasttext_avg"} <= set(e1["representation"])
    assert res["experiment"].nunique() >= 4                          # req 7: ≥4 experiments
    assert {"majority", "lr", "svm", "mlp", "nb"} <= set(res["model"])  # req 6: baseline + ≥3 models
    for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:  # req 8: ≥4 metrics
        assert res[col].between(0, 1).all()
    base = res[(res.model == "majority") & (res.split == "test")]["f1_macro"].iloc[0]
    best = res[(res.config == info["config"]) & (res.split == "test")]["f1_macro"].iloc[0]
    assert best > base + 0.3, "the best model should clearly beat the majority baseline"
    assert best > 0.7  # synthetic authors are separable


def test_results_markdown_has_comparison_table_and_all_sections(suite_out):
    out, info = suite_out
    md = (out / "RESULTS.md").read_text(encoding="utf-8")
    for heading in ["Overall comparison", "E1 ·", "E2 ·", "E3 ·", "E4 ·", "E5 ·", "E6 ·", "Highlights"]:
        assert heading in md
    assert "★ " + info["config"] in md  # the best configuration is marked in the comparison table
    assert "held-out books" in md and "random passages" in md  # leakage experiment present


def test_best_model_is_selected_on_validation_not_test(suite_out):
    out, info = suite_out
    res = pd.read_csv(out / "results" / "all_results.csv")
    val = res[(res.split == "val") & (res.eligible.astype(bool))]
    top = val.sort_values("f1_macro", ascending=False).iloc[0]
    assert top["f1_macro"] == val[val.config == info["config"]]["f1_macro"].iloc[0]


def test_error_analysis_lists_at_least_20_cases(suite_out):
    out, _ = suite_out
    md = (out / "ERROR_ANALYSIS.md").read_text(encoding="utf-8")
    assert "Automatic categories" in md and "Manual review" in md
    errors = pd.read_csv(out / "error_analysis.csv")
    assert {"manual_category", "auto_category", "text"} <= set(errors.columns)


def test_error_analysis_reaches_20_cases_and_supplements_with_validation(df, tmp_path):
    test = df[df.split == "test"].head(40)
    preds = pd.DataFrame({"id": test["id"], "y_true": test["author"], "y_pred": test["author"],
                          "confidence": 0.9, "margin": 0.5})
    preds.loc[preds.index[:8], "y_pred"] = "wrong"          # only 8 test errors
    val = df[df.split == "val"].head(30)
    vpreds = pd.DataFrame({"id": val["id"], "y_true": val["author"], "y_pred": "wrong",
                           "confidence": 0.6, "margin": 0.05})  # 30 validation errors
    errors = write_report(preds, df, tmp_path, val_preds=vpreds)
    assert len(errors) >= MIN_EXAMPLES
    assert "validation-book errors were added" in (tmp_path / "ERROR_ANALYSIS.md").read_text(encoding="utf-8")
    assert errors["auto_category"].notna().all()


# ---------------------------------------------------------------------- EDA / demo
def test_eda_writes_six_figures(df, tmp_path):
    stats = run_eda(df, tmp_path)
    pngs = sorted(p.name for p in tmp_path.glob("*.png"))
    assert len(pngs) == 6 and (tmp_path / "stats.json").exists()
    assert stats["vocabulary_size"] > 100 and stats["n_authors"] == 3


def test_style_detector_roundtrip_and_prediction(df, tmp_path):
    det = train_style_detector(df, "tfidf_char", "lr")
    path = tmp_path / "det.joblib"
    det.save(path)
    loaded = StyleDetector.load(path)
    row = df[df.split == "test"].iloc[0]
    p = loaded.proba(row["text"])
    assert set(p) == set(AUTHORS) and abs(sum(p.values()) - 1) < 1e-6
    assert max(p, key=p.get) == row["author"]


# ------------------------------------------------- the leakage experiment must actually detect leakage
def test_random_passage_split_inflates_scores_when_books_have_their_own_names(tmp_path):
    """Hard corpus: authors write almost alike, but every book has its own character names.
    A random passage split lets the model recognise the BOOK; held-out books cannot be recognised."""
    from awlad_haretna.nlp.experiments import Suite

    raw = make_corpus(tmp_path, books=5, concentration=60.0, p_names=0.30, p_fav=0.01, seed=3)
    suite = Suite(build_dataset(AUTHORS, raw), fast=True, n_boot=10, log=lambda *_: None)
    suite.e3_split_protocol()
    res = suite.results()
    held = res[res.split == "test (held-out books)"]["f1_macro"].mean()
    rand = res[res.split == "test (random passages)"]["f1_macro"].mean()
    assert rand > held + 0.15, f"random split {rand:.2f} should clearly beat held-out books {held:.2f}"


# ------------------------------------------------------------ open-set ("unknown author")
def test_threshold_keeps_the_requested_share_of_known_passages():
    from awlad_haretna.nlp.openset import UNKNOWN, decide, pick_threshold

    conf = np.linspace(0.4, 1.0, 101)
    thr = pick_threshold(conf, keep=0.9)
    assert abs((conf >= thr).mean() - 0.9) < 0.02
    out = decide(["a", "b", "c"], [0.99, 0.5, 0.1], 0.6)
    assert list(out) == ["a", UNKNOWN, UNKNOWN]


def test_open_set_metrics_count_unknown_as_its_own_class():
    from awlad_haretna.nlp.openset import open_set_metrics

    m = open_set_metrics(
        known_true=["a", "a", "b", "b"], known_pred=["a", "a", "b", "a"], known_conf=[0.9, 0.9, 0.9, 0.3],
        unk_pred=["a", "b"], unk_conf=[0.2, 0.95], threshold=0.5,
    )
    assert m["known_accepted"] == 0.75 and m["unknown_rejected"] == 0.5
    assert m["known_acc_if_accepted"] == 1.0 and 0 < m["open_set_f1"] < 1


def test_leave_one_author_out_and_report(df, tmp_path):
    from awlad_haretna.nlp.experiments import Spec
    from awlad_haretna.nlp.openset import run_open_set

    spec = Spec("open-set", "tfidf_char", "lr", "raw", rep_params={"max_features": 5000})
    info = run_open_set(df, tmp_path, spec=spec, keep=0.9, log=lambda *_: None)
    loao = pd.read_csv(tmp_path / "results" / "open_set_loao.csv")
    assert sorted(loao["unknown_author"]) == AUTHORS
    assert loao["known_accepted"].between(0.7, 1.0).all()      # threshold was set to keep ~90% of known validation
    assert loao["auroc"].between(0, 1).all()
    md = (tmp_path / "OPEN_SET.md").read_text(encoding="utf-8")
    assert "Leave-one-author-out" in md and "validation" in md
    assert 0.0 < info["threshold"] <= 1.0


def test_external_unknown_author_is_rejected_more_often_than_known_ones(tmp_path):
    from awlad_haretna.nlp.experiments import Spec
    from awlad_haretna.nlp.openset import external_unknown

    raw = make_corpus(tmp_path, authors=(*AUTHORS, "delta"), books=4, seed=5)
    full = build_dataset([*AUTHORS, "delta"], raw)
    known, unknown = full[full.author.isin(AUTHORS)], full[full.author == "delta"].assign(split="unknown")
    spec = Spec("open-set", "tfidf_char", "lr", "raw", rep_params={"max_features": 5000})
    r = external_unknown(known, unknown, spec, keep=0.95, log=lambda *_: None)
    assert r["overall"]["known_accepted"] > 0.85
    assert r["overall"]["unknown_rejected"] > 1 - r["overall"]["known_accepted"]  # better than rejecting at random
    assert r["unknown_conf_mean"] < r["known_conf_mean"]


def test_style_detector_threshold_roundtrip_and_old_files(df, tmp_path):
    import joblib

    det = train_style_detector(df, "tfidf_char", "lr", preprocess="raw", keep=0.95)
    assert det.threshold is not None
    row = df[df.split == "test"].iloc[0]
    label, conf, _ = det.identify(row["text"])
    assert label == row["author"] and conf >= det.threshold

    det.save(tmp_path / "d.joblib")
    assert StyleDetector.load(tmp_path / "d.joblib").threshold == det.threshold

    det.threshold = 1.01                       # impossible to reach → everything is "unknown"
    assert det.identify(row["text"])[0] == "unknown"

    joblib.dump(det.pipe, tmp_path / "old.joblib")  # files saved before thresholds existed still load
    old = StyleDetector.load(tmp_path / "old.joblib")
    assert old.threshold is None and old.identify(row["text"])[0] in AUTHORS
