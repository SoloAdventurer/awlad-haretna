"""Builds notebooks/Milestone2_Notebook.ipynb (Colab-ready). Run: python build_notebook.py <repo>"""
import json
import sys
from pathlib import Path

import pandas as pd

repo = Path(sys.argv[1])
manual = pd.read_csv(repo / "reports" / "error_analysis_manual.csv")
MANUAL = {r.id: [r.manual_category, r.likely_cause, r.suggested_fix] for r in manual.itertuples()}

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md("""
# Milestone 2: Model Development, Experimental Evaluation and Error Analysis
## Awlad Haretna (أولاد حارتنا): Arabic literary author attribution

**Team:** Mohamed Kotb · Karim Ehab · Mazen Karim

**Task.** Given a ~150-word passage of Modern Standard Arabic literary prose, predict which of **ten writers**
wrote it: Tawfiq al-Hakim, Naguib Mahfouz, Taha Hussein, Mustafa Lutfi al-Manfaluti, Gibran Khalil Gibran,
Abbas Mahmoud al-Aqqad, Mustafa Sadiq al-Rafii, Ibrahim al-Mazini, Muhammad Husayn Haykal and Ahmad Amin.
The dataset has 15,570 passages from 90 Hindawi books (at most 200 passages per book). It is split by
**whole book**: every passage of a book is in exactly one of train / validation / test, so no model is ever
tested on a book it has seen.

**Protocol (no leakage).** Every configuration is trained on the *train* books and selected on the
*validation* books. It is reported **once** on the *test* books. All models use the same test set.

### How to run (Google Colab)
1. *Runtime → Change runtime type → **T4 GPU***. The GPU is needed for the CAMeLBERT fine-tune and speeds up e5.
2. Run all cells (*Runtime → Run all*). When asked, upload **`src.zip`** (the project's Python package) and
   **`dataset.csv`** (the labelled passages from Milestone 1).
3. A full run takes roughly 3–4 hours: the classical grid runs on Colab's CPU, the e5 embeddings and the transformer
   (about 30–45 minutes) on the T4. Keep the browser tab open so Colab doesn't disconnect an idle session.
   Set `FAST = True` below for a ~20-minute smoke run.
4. The last cell downloads `m2_outputs.zip`, which holds all result tables and figures. It contains no book text.

> **Copyright.** `dataset.csv` holds text from copyrighted books. Keep this Colab session private. The notebook
> never prints a full passage, only excerpts of at most 100 characters in the error analysis.
""")

code("""
FAST = False          # True = smaller grids for a quick check; the submitted run uses False
RUN_FINETUNE = True   # fine-tune CAMeLBERT (needs the GPU runtime)
E5_MODEL = "intfloat/multilingual-e5-base"
TRANSFORMER = "CAMeL-Lab/bert-base-arabic-camelbert-msa"
""")

md("## 0 · Setup")
code("""
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)")
!pip install -q "gensim>=4.4" nltk sentence-transformers arabic-reshaper python-bidi
""")
code("""
import os, sys, zipfile, hashlib
if not (os.path.exists("src.zip") and (os.path.exists("dataset.csv") or os.path.exists("data/processed/dataset.csv"))):
    from google.colab import files
    up = files.upload()                      # choose src.zip and dataset.csv
zipfile.ZipFile("src.zip").extractall(".")
os.makedirs("data/processed", exist_ok=True)
if os.path.exists("dataset.csv"):
    os.replace("dataset.csv", "data/processed/dataset.csv")
sys.path.insert(0, os.path.abspath("src"))
os.environ["PYTHONPATH"] = os.path.abspath("src")   # so `!python -m awlad_haretna...` finds the package too

EXPECTED = "fe8070c1f6171ce51f2cc897a3261089300bec68be548607ae98aabf94440a44"
digest = hashlib.sha256(open("data/processed/dataset.csv", "rb").read()).hexdigest()
print("dataset.csv sha256 OK" if digest == EXPECTED else f"WARNING: checksum differs ({digest[:12]}…)")
""")
code("""
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, Image, display

from awlad_haretna.nlp.experiments import Suite, Spec, build_pipeline, _section, md_table, render_markdown
from awlad_haretna.nlp.preprocess import PRESETS, preprocess
from awlad_haretna.nlp.models import make_classifier
from awlad_haretna.nlp.error_analysis import analyze, write_report
from awlad_haretna.nlp import m2_figures as figs

warnings.filterwarnings("ignore", category=FutureWarning)
REPORTS, FIGS = Path("reports"), Path("reports/figures")
(REPORTS / "results").mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
show = lambda s: display(Markdown(s))
""")

md("""
## 1 · Data and the book-level split
Passages and books per author and split. The test books are the same for every model.
""")
code("""
df = pd.read_csv("data/processed/dataset.csv")
print(f"{len(df):,} passages · {df['book_id'].nunique()} books · mean {df['n_words'].mean():.0f} words/passage")
summary = (df.groupby(["author", "split"]).agg(passages=("id", "size"), books=("book_id", "nunique"))
             .unstack("split").reindex(columns=["train", "val", "test"], level=1))
display(summary)
# no book appears in two splits
assert df.groupby("book_id")["split"].nunique().max() == 1
""")

md("""
## 2 · Preprocessing presets
The preprocessing pipeline from Milestone 1, exposed as presets that experiment E2 ablates. The example is a
sentence we wrote ourselves, not book text.
""")
code("""
example = "وَقَالَ الرَّجُلُ إِنَّ الْأَدَبَ هُوَ مِرْآةُ الْحَيَاةِ، وَلَيْسَ مُجَرَّدَ كَلِمَاتٍ!"
for name, cfg in PRESETS.items():
    print(f"{name:18s} {preprocess(example, cfg)}")
""")

md("""
## 3 · Models
| # | Model | Role | Key settings |
|---|---|---|---|
| 1 | **Majority class** | trivial baseline (the floor) | always predicts the most frequent training author |
| 2 | **Multinomial Naive Bayes** | classical baseline | α = 0.1, on BoW / TF-IDF counts |
| 3 | **Logistic Regression** | strong linear model | C = 10, `class_weight="balanced"`, max_iter = 2000 |
| 4 | **Linear SVM** | margin-based linear model | C = 1, `class_weight="balanced"` |
| 5 | **MLP** | neural network | one hidden layer of 256 ReLU units, Adam, early stopping (10% internal validation) |
| 6 | **word2vec / fastText average** | embedding-based | 100-d vectors trained on the training passages (window 5, min_count 2, 10 epochs; fastText char 2–5-grams) → mean vector → LR / SVM / MLP |
| 7 | **multilingual-e5-base + classifier** | pretrained sentence embeddings (advanced) | frozen `intfloat/multilingual-e5-base` (768-d, `passage:` prefix, L2-normalised) → LR / SVM / MLP |
| 8 | **CAMeLBERT-MSA fine-tuned** | pretrained Transformer (advanced) | `CAMeL-Lab/bert-base-arabic-camelbert-msa`, 3 epochs, batch 16, max length 320, lr 2e-5, AdamW (wd 0.01), 10% linear warm-up, class-weighted loss, best epoch chosen on validation macro-F1 |

**Text representations:** bag-of-words counts; TF-IDF over words (uni+bi-grams, sublinear tf); TF-IDF over
character 2–5-grams within word boundaries (`char_wb`, sublinear tf). Each sklearn model is one `Pipeline`:
*preprocess → represent → classify*. The pipeline is fitted on the training books only, so the vocabulary and IDF weights never see validation or test text.
""")
code("""
spec = Spec("demo", "tfidf_char", "svm", preprocess="norm")
print(build_pipeline(spec))
for m in ("majority", "nb", "lr", "svm", "mlp"):
    print(f"{m:9s}", make_classifier(m))
""")

code("""
suite = Suite(df, sbert=[E5_MODEL], cache_dir="cache", fast=FAST, n_boot=300)
T0 = time.time()
def res(): return suite.results()
""")

EXPS = [
    ("e1_representations", "E1", "Text representations",
     """**Objective.** Find which text representation captures authorial style best when the classifier is held fixed.

**Setup.** Logistic regression (C = 10, balanced) on: bag-of-words, TF-IDF words, TF-IDF character n-grams,
averaged word2vec, averaged fastText and frozen multilingual-e5 sentence embeddings. Each representation uses its default preprocessing
(tokens for word-level features, normalised text for character features). Trained on train, scored on val and test.""",
     """**Discussion.** Character n-grams come first. Authorial style lives in sub-word material: clitics and prefixes
(وَ، فَ، بِـ، الـ), verb morphology, function words and punctuation habits. Character n-grams capture all of it and
cope with Arabic's rich morphology. Word TF-IDF is next, and plain counts (BoW) lose a few points because
frequent topical words dominate them. Averaged word2vec/fastText vectors fall far behind: averaging 150 word vectors washes out
the order and frequency cues that separate authors. The pretrained e5 encoder is the weakest of all. It is built
for *semantic* similarity (what a passage is about), not *style* (how it is written), and its drop from
validation to test shows that it leans on book topics that do not carry over to new books."""),
    ("e2_preprocessing", "E2", "Preprocessing ablation",
     """**Objective.** Measure how each preprocessing step (diacritic removal, letter normalisation, tokenisation,
stop-word removal, stemming) affects attribution, and test a style-only view of the text (function words only).

**Setup.** TF-IDF word + LR under seven presets: `raw`, `norm`, `tokens`, `no_stopwords`, `stem`,
`no_stopwords_stem` and `function_words`. TF-IDF character + LR under `raw`, `norm` and `tokens`.""",
     """**Discussion.** Heavier preprocessing does **not** help. Removing stop-words lowers macro-F1 because
function words are among the strongest style markers. With **function words alone** (no content words at all) the
model still clearly beats the baseline and chance (1/10), which confirms that the model learns style and not just topic.
For character n-grams, normalised text is best on validation while the raw text (diacritics, original letter forms,
punctuation) scores higher on test; editors' habits carry some signal, but not consistently across books. Stemming helps
word features slightly, because it merges inflected forms. Known limitation: for `tfidf_word / raw`, the word tokenizer (`\\w+`) splits words at diacritics. This affects
only that row."""),
    ("e3_split_protocol", "E3", "Split protocol (leakage check)",
     """**Objective.** Quantify how much a *random passage split* would inflate the scores compared with our *held-out-book* split.

**Setup.** The same two models (TF-IDF char + LR, TF-IDF word + LR) are trained (a) on the train books and tested on the
test books, and (b) on a random passage split with the same train and test sizes, where passages from the same book end up on both sides.""",
     """**Discussion.** The random split scores about ten points higher for both models. With ten authors who share topics and
genres, a random split lets the model recognise the *book* (its names, places, topics and editing) instead of the author.
With three authors this gap was under one point. This experiment justifies the book-level protocol: it gives the honest
estimate of how the model performs on a *new* book by the same author."""),
    ("e4_sensitivity", "E4", "Sensitivity: passage length and training-set size",
     """**Objective.** (a) How much text the model needs at prediction time; (b) how much training data it needs.

**Setup.** TF-IDF char + LR. (a) Train on full passages; at test time keep only the first 25, 50 or 100 words, or the full passage.
(b) Train on a stratified 10%, 25% or 50% of the training passages; test on the full test set.""",
     """**Discussion.** Length matters most: with 25 words macro-F1 drops by about 0.30, and 100 words come within a few points
of the full passage. Unlike in the three-author setting, training size matters too: 10% of the training data loses more than
ten points, and the curve is still rising at 100%. More books per author, and especially more *kinds* of books, would help."""),
    ("e5_hyperparameters", "E5", "Hyper-parameters",
     """**Objective.** Tune the main hyper-parameters of the character-n-gram model and check how sensitive it is.

**Setup.** TF-IDF char + LR, normalised text. (a) Regularisation C ∈ {0.1, 1, 10, 100}. (b) Character n-gram range ∈
{(1,3), (2,4), (2,5), (3,6)}. Selection uses validation macro-F1 only.""",
     """**Discussion.** Regularisation matters with ten classes: C = 0.1 costs about 15 points, and F1 keeps rising up to C = 100,
because the model needs a weak penalty to use many author-specific n-grams. Ranges that include 4- and 5-grams beat (1,3),
because longer n-grams capture whole affixes and short function words; (2,4), (2,5) and (3,6) are within each other's
confidence intervals."""),
    ("e6_models", "E6", "Model comparison",
     """**Objective.** Compare classifiers of increasing complexity on the same features, against a trivial baseline.

**Setup.** Majority baseline; NB, LR, linear SVM and MLP on TF-IDF char and TF-IDF word; LR, SVM and MLP on averaged fastText
and on frozen e5 embeddings. The fine-tuned CAMeLBERT (section 5) is added to the same table afterwards.""",
     """**Discussion.** The majority baseline (macro-F1 ≈ 0.03 with ten classes) shows that every model learns real signal. On
character n-grams the **linear SVM** is best, a few points above logistic regression, with Naive Bayes well behind. The MLP adds
no gain and trains much longer, because the problem is close to linearly separable in this high-dimensional space. The choice
of **representation** matters far more than the choice of classifier: dense embeddings (fastText, e5) lose 25–35 points
whatever classifier is put on top."""),
]

md("## 4 · Experiments")
for fn, exp, title, intro, disc in EXPS:
    md(f"### {exp} · {title}\n" + intro)
    code(f"""
suite.{fn}()
show(_section(res(), "{exp}"))
print(f"elapsed {{(time.time() - T0) / 60:.1f}} min")
""")
    if exp == "E1":
        code("""
t = res().query("experiment == 'E1' and split == 'test'").sort_values("f1_macro", ascending=False)
for r in t.itertuples():
    print(f"{r.representation:40s} test macro-F1 {r.f1_macro:.3f}")
""")
    md(disc)

md("""
## 5 · Advanced model: fine-tuned Arabic BERT (CAMeLBERT-MSA)
**Why.** A pretrained Transformer reads the passage in context and has learnt Arabic morphology from billions of
words, so it is the natural *advanced* baseline. **How.** The same train/val/test books and the same normalised text;
the whole network is fine-tuned with a 10-way classification head. The epoch with the best validation macro-F1 is kept, and test is scored once.
The script writes its results in the same schema, so they are merged into the comparison table.
""")
code("""
if RUN_FINETUNE and torch.cuda.is_available():
    args = "--limit 300 --epochs 1" if FAST else "--epochs 3"
    !python -m awlad_haretna.nlp.finetune --model {TRANSFORMER} {args} --max-len 320 --batch-size 16 --lr 2e-5 --out reports/results
else:
    print("Skipping the fine-tune (no GPU or RUN_FINETUNE=False); using reports/results/transformer_*.csv if present.")
""")
code("""
R = REPORTS / "results"
if (R / "transformer_results.csv").exists():
    suite.add_external(R / "transformer_results.csv", R / "transformer_predictions.csv", R / "transformer_val_predictions.csv")
    tr = pd.read_csv(R / "transformer_results.csv")
    display(tr[["config", "split", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_ci_lo", "f1_ci_hi", "fit_seconds"]].round(3))
else:
    print("No transformer results found.")
""")

md("""
## 6 · Comparative analysis
All models and configurations, ranked by **validation** macro-F1. The ★ marks the configuration selected on validation.
Test numbers are shown for reporting only and are never used for selection.
""")
code("""
info = suite.write_outputs(REPORTS)          # all_results.csv, best_config.json, best_predictions.csv, RESULTS.md
BEST = tuple(json.loads((REPORTS / "results" / "best_config.json").read_text(encoding="utf-8")).values())
print("Selected on validation:", BEST)
md_all = (REPORTS / "RESULTS.md").read_text(encoding="utf-8")
show(md_all.split("## E1")[0])
""")
code("""
R = res()
best_preds = suite.test_preds[BEST]
paths = figs.all_figures(R, best_preds, BEST[1], FIGS)
for p in paths[:2] + paths[2:7]:
    display(Image(str(p)))
""")
code("""
from sklearn.metrics import classification_report
print(f"Per-author report for the selected model ({BEST[1]}):")
print(classification_report(best_preds["y_true"], best_preds["y_pred"], digits=3))
v = R[R.split == "val"].set_index(["experiment", "config"])["f1_macro"]
fs = R[R.split == "val"].set_index(["experiment", "config"])["fit_seconds"]
top = v.sort_values(ascending=False).head(5)
show(md_table(pd.DataFrame({"configuration": [k[1] for k in top.index], "val F1": top.round(3).values,
                            "fit seconds": [fs[k] for k in top.index]})))
""")
md("""
**Best model and justification.** The selected configuration has the highest validation macro-F1. Its test score is
inside the confidence intervals of the other top character-n-gram models, so these models are statistically tied on test.
We keep the validation choice instead of picking the test winner, which would be leakage. The character-n-gram linear models
also train in seconds on a CPU, need no GPU at inference, and are easy to interpret: the largest weights are actual
character sequences. That is why this model also runs inside the project's web app.
""")

md("""
## 7 · Error analysis
The error analysis uses the **selected model** (chosen on validation in section 6), which is also the one the application
uses. With ten authors it makes a few hundred test errors, too many to review one by one, so we reviewed a **stratified sample
of 40**: in proportion to the books where errors occur, with at least one from every book that has an error. Below: errors per
test book, then the reviewed sample with expected vs. predicted author, margin, a short excerpt, a category, the likely cause
and a suggested fix.
""")
code(f"""
MANUAL = {json.dumps(MANUAL, ensure_ascii=False, indent=0)}
""")
code("""
KEY = BEST
ea = analyze(suite.test_preds[KEY], df)
err = ea[~ea["correct"]].sort_values("confidence", ascending=False).copy()
print(f"test errors: {len(err)} of {len(ea)} ({len(err) / len(ea):.1%})")
err["manual_category"] = err["id"].map(lambda i: MANUAL.get(i, ["(not reviewed)"])[0])
err["likely_cause"] = err["id"].map(lambda i: MANUAL.get(i, ["", "", ""])[1])
err["suggested_fix"] = err["id"].map(lambda i: MANUAL.get(i, ["", "", ""])[2])
err["excerpt"] = err["text"].str.replace(r"\\s+", " ", regex=True).str[:100]
pd.set_option("display.max_colwidth", 140)
per_book = (ea.groupby(["y_true", "title"]).agg(passages=("id", "size"), errors=("correct", lambda c: int((~c).sum())))
              .assign(rate=lambda d: (d.errors / d.passages).round(2)).sort_values("errors", ascending=False))
display(per_book.head(10))
reviewed = err[err["manual_category"] != "(not reviewed)"]
print(f"reviewed sample: {len(reviewed)} of {len(err)} errors")
display(reviewed[["id", "y_true", "y_pred", "margin", "excerpt", "manual_category", "likely_cause"]].reset_index(drop=True))
""")
code("""
show(md_table(reviewed["manual_category"].value_counts().rename_axis("category").reset_index(name="count")))
show(md_table(err.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False).head(10)
              .rename("count").reset_index()))
p = figs.error_categories(reviewed[["manual_category"]], FIGS / "m2_error_categories.png"); display(Image(str(p)))
print(f"near-ties (margin < 0.05): {(err.margin < 0.05).sum()} of {len(err)}")
""")
code("""
# Bonus: do the transformer and the n-gram model fail on the same passages?
tkeys = [k for k in suite.test_preds if k[1].startswith("transformer:")]
if tkeys:
    tp = suite.test_preds[tkeys[0]].set_index("id")
    t_err = set(tp.index[tp.y_true != tp.y_pred]); c_err = set(err["id"])
    print(f"transformer errors {len(t_err)} · n-gram errors {len(c_err)} · both {len(t_err & c_err)}")
""")
md("""
**Patterns.**
1. **Genre, not author.** The book-level split assigns books at random, so for four authors one genre landed only in the
test set, and the model gives those passages to an author whose *training* books are in that genre. Haykal's only novel
(*زينب*) goes to the novelists al-Manfaluti and al-Mazini; al-Manfaluti's essays (*النظرات*) go to the essayist Ahmad Amin;
Ahmad Amin's Islamic intellectual history (*فجر الإسلام*) goes to al-Rafii and Haykal; al-Mazini's two novels are spread over
other authors. Four test books produce more than half of all errors.
2. **Quoted and third-party text (12 of 40):** classical tafsir and hadith in al-Aqqad's *المرأة في القرآن*, scripture in Gibran,
al-Ma'arri's verse in Taha Hussein's study, classical anecdotes in Ahmad Amin. The words are not the author's, and religious
quotation pulls passages toward al-Rafii, whose training books quote the Qur'an and classical prose heavily.
3. **Topic: Islamic and historical scholarship (7):** hadith compilation, sects, usul and Fatimid history carry little author
signal; in training this vocabulary belongs mostly to al-Rafii and Haykal.
4. **Shared essay register (8), dialogue (5) and translation (2):** didactic essays are close across the essayists; short
dialogue turns from al-Mazini's novels go to Mahfouz or al-Hakim; Taha Hussein's translation of Gide is in Gide's voice.

**Improvements.** (i) Stratify the book split by genre, so every author who wrote both fiction and non-fiction has both in
training; (ii) strip quotations (verse, tafsir, scripture) before prediction; (iii) **abstain** when the margin is small, or
aggregate several passages before deciding (E4 shows how much more text helps); (iv) exclude translated books; (v) add more
books per author (the E4 learning curve is still rising).

**Effect on the system.** The same classifier is the "AI detective" in the app's guessing game and the style judge in the
persona evaluation. A persona that talks about Islam or Arabic eloquence will drift toward al-Rafii, and essayist personas can
be mistaken for each other, so the app should show the margin and judge style over several answers.
""")


md("## 8 · Export results (no book text)")
code("""
import shutil
out = Path("m2_outputs"); shutil.rmtree(out, ignore_errors=True); out.mkdir()
for f in ["all_results.csv", "best_config.json", "best_predictions.csv", "best_val_predictions.csv",
          "transformer_results.csv", "transformer_predictions.csv", "transformer_val_predictions.csv"]:
    if (REPORTS / "results" / f).exists():
        shutil.copy(REPORTS / "results" / f, out / f)
shutil.copy(REPORTS / "RESULTS.md", out / "RESULTS.md")
err[["id", "y_true", "y_pred", "confidence", "margin", "manual_category", "likely_cause", "suggested_fix"]].to_csv(
    out / "error_analysis_manual.csv", index=False)
for p in FIGS.glob("m2_*.png"):
    shutil.copy(p, out / p.name)
shutil.make_archive("m2_outputs", "zip", out)
print(f"total runtime {(time.time() - T0) / 60:.1f} min")
try:
    from google.colab import files; files.download("m2_outputs.zip")
except ImportError:
    print("saved m2_outputs.zip")
""")

md("""
## 9 · References
- Hindawi Foundation for Education and Culture: free e-book editions of the works of all ten authors (source of the corpus). https://www.hindawi.org
- Inoue, G., Alhafni, B., Baimukan, N., Bouamor, H., Habash, N. (2021). *The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models.* WANLP. Model: `CAMeL-Lab/bert-base-arabic-camelbert-msa`.
- Wang, L. et al. (2022). *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (E5). Model: `intfloat/multilingual-e5-base`.
- Wolf, T. et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP (Hugging Face Transformers).
- Reimers, N., Gurevych, I. (2019). *Sentence-BERT.* EMNLP (sentence-transformers library).
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
- Řehůřek, R., Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora* (gensim); Mikolov et al. (2013) word2vec; Bojanowski et al. (2017) fastText.
- Taghva, K., Elkhoury, R., Coombs, J. (2005). *Arabic Stemming without a Root Dictionary* (ISRI stemmer, via NLTK).
- Stamatatos, E. (2009). *A Survey of Modern Authorship Attribution Methods.* JASIST 60(3).
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = repo / "notebooks" / "Milestone2_Notebook.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
