"""Compact (10–12 page) Milestone 2 report → HTML, then PDF with Edge headless.

usage: python build_report.py <repo> <results_dir> <out_dir>
results_dir = the unzipped m2_outputs.zip from the Colab run of Milestone2_Notebook.ipynb.
"""
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

repo, rdir, out = (Path(a) for a in sys.argv[1:4])
sys.path.insert(0, str(repo / "src"))
from awlad_haretna.nlp import m2_figures as F  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
FIG = out / "figures"
res = pd.read_csv(rdir / "all_results.csv")
if not res["config"].str.startswith("transformer:").any() and (rdir / "transformer_results.csv").exists():
    res = pd.concat([res, pd.read_csv(rdir / "transformer_results.csv").assign(eligible=True)], ignore_index=True)
BEST = json.loads((rdir / "best_config.json").read_text(encoding="utf-8"))
BCFG = BEST["config"]
bp = pd.read_csv(rdir / "best_predictions.csv")
tp = pd.read_csv(rdir / "transformer_predictions.csv")
manual = pd.read_csv(rdir / "error_analysis_manual.csv")
df = pd.read_csv(repo / "data" / "processed" / "dataset.csv")
F.all_figures(res, bp, BCFG, FIG, manual)
F.confusion(tp, FIG / "m2_confusion_transformer.png", "Confusion matrix · fine-tuned CAMeLBERT")

esc = html.escape
f3 = "{:.3f}".format
TR = "transformer:bert-base-arabic-camelbert-msa / norm / finetune"
E5 = "sbert:intfloat/multilingual-e5-base / norm"


def short(c):
    return c.replace("sbert:intfloat/multilingual-e5-base", "e5-base").replace(
        "transformer:bert-base-arabic-camelbert-msa", "CAMeLBERT-msa")


def g(exp, cfg, split="test"):
    d = res[(res.experiment == exp) & (res.config == cfg) & (res.split == split)]
    return d.iloc[0]


def pairs(exp=None):
    d = res if exp is None else res[res.experiment == exp]
    v = d[d.split == "val"].set_index(["experiment", "config"])["f1_macro"].rename("val_f1")
    t = d[d.split == "test"].set_index(["experiment", "config"])
    return t.join(v, how="inner").reset_index()


def ci(r):
    return f"{f3(r.f1_macro)} <span class='ci'>({f3(r.f1_ci_lo)}–{f3(r.f1_ci_hi)})</span>"


def table(headers, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def code(s):
    return f"<code>{esc(short(s))}</code>"


def star(c):
    return code(c) + (" ★" if c == BCFG else "")


def exp_tbl(exp, label=None):
    p = pairs(exp)
    if p.empty:
        d = res[res.experiment == exp]
        return table(["configuration", "evaluated on", "acc.", "macro-F1 (95% CI)"],
                     [[code(r.config), esc(r.split.replace("test ", "")), f3(r.accuracy), ci(r)] for r in d.itertuples()], "c")
    rows = [[(label(r.config) if label else star(r.config)), f3(r.val_f1), f3(r.accuracy), ci(r)] for r in p.itertuples()]
    return table(["configuration", "val F1", "test acc.", "test macro-F1 (95% CI)"], rows, "c")


def fig(name, cap, w=100):
    return f'<figure style="width:{w}%"><img src="figures/{name}"/><figcaption>{cap}</figcaption></figure>'


def side(left, right, lw=52):
    return f'<div class="row"><div style="width:{lw}%">{left}</div><div style="width:{100 - lw - 2}%">{right}</div></div>'


# ---------------------------------------------------------------- numbers
bv, bt = g(BEST["experiment"], BCFG, "val"), g(BEST["experiment"], BCFG)
trv, trt = g("E6", TR, "val"), g("E6", TR)
e5v = {m: g("E6", f"{E5} / {m}", "val") for m in ("lr", "svm", "mlp")}
e5t = {m: g("E6", f"{E5} / {m}") for m in ("lr", "svm", "mlp")}
maj = g("E6", "tfidf_word / tokens / majority")
fw = g("E2", "tfidf_word / function_words / lr")
e4 = res[res.experiment == "E4"].set_index("split")["f1_macro"]
e3 = res[res.experiment == "E3"]
gap = {r: e3[(e3.config.str.startswith(r)) & (e3.split == "test (random passages)")].f1_macro.iloc[0]
       - e3[(e3.config.str.startswith(r)) & (e3.split == "test (held-out books)")].f1_macro.iloc[0]
       for r in ("tfidf_char", "tfidf_word")}
nsp = df.groupby("split").size()
P, R, F1, S = precision_recall_fscore_support(bp.y_true, bp.y_pred, labels=F.AUTHORS, zero_division=0)
Pt, Rt, F1t, _ = precision_recall_fscore_support(tp.y_true, tp.y_pred, labels=F.AUTHORS, zero_division=0)
m = tp.merge(bp, on="id", suffixes=("_t", "_b"))
t_err, b_err = set(tp.id[tp.y_true != tp.y_pred]), set(bp.id[bp.y_true != bp.y_pred])
both = len(t_err & b_err)
either = ((m.y_pred_t == m.y_true_t) | (m.y_pred_b == m.y_true_b)).mean()
agree = (m.y_pred_t == m.y_pred_b).mean()
n_err, n_test = len(b_err), len(bp)
near = int((manual.margin < 0.15).sum())
tr_min = trt.fit_seconds / 60

# ---------------------------------------------------------------- overall table
allp = pairs().sort_values("val_f1", ascending=False).drop_duplicates("config")
overall = table(
    ["#", "exp", "configuration", "val F1", "acc.", "prec.", "rec.", "w-F1", "test macro-F1 (95% CI)", "train s"],
    [[str(i), r.experiment, star(r.config), f3(r.val_f1), f3(r.accuracy), f3(r.precision_macro), f3(r.recall_macro),
      f3(r.f1_weighted), ci(r), f"{r.fit_seconds:.0f}"] for i, r in enumerate(allp.itertuples(), 1)], "c xs")

# ---------------------------------------------------------------- error table
text = df.set_index("id")["text"]
title = df.set_index("id")["title"]
tr_ok = dict(zip(tp.id, tp.y_true == tp.y_pred, strict=True))
err_rows = []
for i, r in enumerate(manual.itertuples(), 1):
    ex = re.sub(r"\s+", " ", text.get(r.id, ""))[:70]
    err_rows.append([str(i), f"{F.NAMES[r.y_true]} → {F.NAMES[r.y_pred]}", f"{r.confidence:.2f}/{r.margin:.2f}",
                     f'<span dir="rtl" lang="ar" class="ar">{esc(ex)}…</span>', esc(r.manual_category),
                     esc(r.likely_cause), "✓" if tr_ok.get(r.id) else "✗"])
fixes = {
    "translated source text": "Flag translated books in the metadata; exclude them or treat them as a separate condition.",
    "quoted poetry / third-party text": "Detect and strip quoted verse and rhymed prose before prediction; abstain if little text remains.",
    "dialogue / colloquial speech": "Normalise dialogue markers; add dialogue-heavy Mahfouz text to training.",
    "play-script format (genre confound)": "Remove “Name :” speaker labels in preprocessing.",
    "topic / genre confusion": "Add more genres per author; down-weight topical content words.",
    "domain-specific terminology": "Add more of Taha Hussein's historical scholarship; topic-masked training.",
    "shared register (ambiguous)": "Abstain when the top-two margin is small, or decide on several passages together.",
}
vc = manual.manual_category.value_counts()
cat_rows = [[esc(c), str(n), f"{n / len(manual):.0%}", str(int(sum(tr_ok.get(i, False) for i in manual.id[manual.manual_category == c]))),
             esc(fixes[c])] for c, n in vc.items()]
conf_pairs = ", ".join(f"{F.NAMES[a]} → {F.NAMES[b]} ({n})" for (a, b), n in
                       manual.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False).items())

# ---------------------------------------------------------------- document
models = table(
    ["#", "model", "role", "configuration / hyper-parameters"],
    [["1", "Majority class", "trivial baseline", "always predicts the most frequent training author"],
     ["2", "Multinomial Naive Bayes", "classical baseline", "α = 0.1 (sparse count / TF-IDF features only)"],
     ["3", "Logistic Regression", "classical, linear", "C = 10, L2, class_weight = balanced, lbfgs, max_iter 2000"],
     ["4", "Linear SVM", "classical, margin", "C = 1, class_weight = balanced; softmax of decision scores used as confidence"],
     ["5", "MLP", "neural network", "1 hidden layer × 256 ReLU, Adam, early stopping on a 10% internal split; 20k features on sparse inputs"],
     ["6", "word2vec / fastText average", "embedding-based", "100-d, window 5, min_count 2, 10 epochs, trained on training passages; mean vector, standardised"],
     ["7", "multilingual-e5-base + LR/SVM/MLP", "advanced: pretrained sentence embeddings",
      "frozen <i>intfloat/multilingual-e5-base</i>, 768-d, “passage:” prefix, ≤512 tokens, L2-normalised then standardised"],
     ["8", "CAMeLBERT-MSA, fine-tuned", "advanced: Transformer",
      f"<i>CAMeL-Lab/bert-base-arabic-camelbert-msa</i> (110M); 3 epochs, batch 16, max len 320, AdamW lr 2e-5, wd 0.01, 10% warm-up, "
      f"grad-clip 1.0, class-weighted loss, best epoch on val F1; {tr_min:.1f} min on a Colab T4"]], "c")

reps = table(
    ["representation", "details", "default prep."],
    [["bow", "word unigram counts, min_df 2, ≤50k features", "tokens"],
     ["tfidf_word", "word 1–2-grams, sublinear tf, min_df 2, ≤100k", "tokens"],
     ["tfidf_char", "<code>char_wb</code> 2–5-grams, sublinear tf, min_df 2, ≤200k", "norm"],
     ["w2v_avg / fasttext_avg", "mean of skip-gram / fastText vectors", "tokens"],
     ["e5-base", "frozen sentence embedding", "norm"]], "c")
preps = table(
    ["preset", "operations (after NFKC + tatweel removal)"],
    [["raw", "nothing else (diacritics, letter forms, punctuation kept)"],
     ["norm", "strip diacritics; unify alef forms, ى → ي"],
     ["tokens", "norm + Arabic-letter tokens only"],
     ["no_stopwords", "tokens − ~150 function words"],
     ["stem / no_sw_stem", "tokens + ISRI stemming (± stop-words)"],
     ["function_words", "keep ONLY function words (style-only view)"]], "c")

EXPS = [
    ("E1", "Text representations",
     "Which representation captures authorial style best when the classifier is fixed?",
     "Logistic regression (C = 10, balanced) on BoW, TF-IDF words, TF-IDF characters, averaged word2vec and fastText, and frozen e5 embeddings.",
     fig("m2_e1_representations.png", "E1: test macro-F1 by representation."),
     f"Character n-grams are best by a wide margin. Style lives in sub-word material: proclitics (و، ف، ب، ال), verb morphology, "
     f"function words and punctuation, and character n-grams capture all of it without a tokenizer. The pretrained e5 encoder is the "
     f"<b>weakest</b> representation (test {f3(e5t['lr'].f1_macro)}). It was trained to place texts with the <i>same meaning</i> close together, "
     f"which is the opposite of what attribution needs, since topic varies more within an author than between authors. Its large drop from "
     f"validation ({f3(e5v['lr'].f1_macro)}) to test shows that it relies on book topics that do not carry over to new books. Averaging "
     f"word2vec/fastText vectors also blurs the frequency cues that distinguish authors."),
    ("E2", "Preprocessing ablation",
     "How does each Milestone 1 preprocessing step affect attribution, and does a style-only view work?",
     "TF-IDF words + LR under seven presets, and TF-IDF characters + LR under raw, norm and tokens.",
     fig("m2_e2_preprocessing.png", "E2: validation and test macro-F1 per preset."),
     f"Heavier preprocessing does not help. Removing stop-words lowers F1, because function words are strong style markers. With "
     f"<b>function words only</b> the model still reaches {f3(fw.f1_macro)} (baseline {f3(maj.f1_macro)}), which is direct evidence that it learns style "
     f"rather than topic. For character n-grams the <b>raw</b> text has the best validation score ({f3(bv.f1_macro)}) and is the selected "
     f"configuration, because diacritics and punctuation carry editor and author habits. Known limitation: in <code>tfidf_word / raw</code> the "
     f"<code>\\w+</code> tokenizer splits words at diacritics."),
    ("E3", "Split protocol (leakage check)",
     "How much would a random passage split inflate the scores compared with our held-out-book split?",
     "The same two models trained and tested (a) train books → test books, (b) on a random passage split of identical size.",
     fig("m2_e3_leakage.png", "E3: held-out books vs random passages."),
     f"The random split inflates macro-F1 by {gap['tfidf_char']:+.3f} for characters and {gap['tfidf_word']:+.3f} for words. Word models "
     f"memorise book-specific names and topics, which a random split rewards. The book-level protocol is the honest estimate for an "
     f"unseen book and is used for every other result in this report."),
    ("E4", "Sensitivity: passage length and training size",
     "How much text is needed at prediction time, and how much training data?",
     "TF-IDF char + LR. (a) Test passages truncated to the first 25/50/100 words; (b) training on stratified 10/25/50% subsets.",
     fig("m2_e4_sensitivity.png", "E4: macro-F1 vs passage length (left) and training size (right)."),
     f"Length matters far more than data size: 25 words give {f3(e4['test (first 25 words)'])}, while 100 words give "
     f"{f3(e4['test (first 100 words)'])}, within a point of the full passage. Only 10% of the training data already reaches "
     f"{f3(e4['test (train=10%)'])}. Character style is learnt from few examples, so more <i>books</i> (variety) would help more than more passages."),
    ("E5", "Hyper-parameters",
     "Tune and check the sensitivity of the character model's main hyper-parameters.",
     "TF-IDF char + LR: C ∈ {0.1, 1, 10, 100}; character n-gram range ∈ {(1,3), (2,4), (2,5), (3,6)}; selection on validation only.",
     fig("m2_e5_hyperparameters.png", "E5: macro-F1 vs C (left) and n-gram range (right)."),
     "Strong regularisation (C = 0.1) costs about two points; from C = 10 upward the curve is flat. Ranges including 4–5-grams beat (1,3) "
     "because they capture whole affixes and short function words. The differences between good settings fall inside the bootstrap "
     "intervals, so the model is robust rather than finely tuned."),
    ("E6", "Model comparison",
     "Compare classifiers of increasing complexity, the pretrained models, and a trivial baseline.",
     "Majority baseline; NB/LR/SVM/MLP on TF-IDF char and word; LR/SVM/MLP on fastText and e5 embeddings; fine-tuned CAMeLBERT (GPU).",
     "",
     f"Every model is far above the majority baseline ({f3(maj.f1_macro)}). On sparse n-grams, NB, LR and SVM are within ~0.01 of each other, "
     f"and the MLP adds nothing, because the task is close to linearly separable in this space. The fine-tuned <b>CAMeLBERT</b> scores validation "
     f"{f3(trv.f1_macro)} / test {ci(trt)}. It clearly beats all dense-embedding models, but stays <b>below</b> the character n-gram models, "
     f"and its confidence interval does not overlap theirs. The representation matters more than the classifier."),
]
exp_html = ""
for k, t, obj, setup, figure, disc in EXPS:
    tbl = exp_tbl(k, (lambda c: star(c)) if k != "E6" else None)
    width = "96%" if k in ("E4", "E5") else "80%"  # charts get the full page width so they stay readable
    body = tbl + figure.replace('style="width:100%"', f'style="width:{width}"')
    exp_html += (f'<div class="exp"><h3>{k} · {t}</h3><p><b>Objective.</b> {obj} <b>Setup.</b> {setup}</p>'
                 f"{body}<p><b>Discussion.</b> {disc}</p></div>")

per_author = table(["author", "n-gram P", "n-gram R", "n-gram F1", "BERT P", "BERT R", "BERT F1", "test passages"],
                   [[F.NAMES[a], f3(P[i]), f3(R[i]), f3(F1[i]), f3(Pt[i]), f3(Rt[i]), f3(F1t[i]), str(int(S[i]))]
                    for i, a in enumerate(F.AUTHORS)], "c")

css = """
@page { size: A4; margin: 16mm 16mm 15mm 16mm; }
body { font-family: 'Segoe UI', Calibri, Arial, sans-serif; font-size: 9.8pt; line-height: 1.48; color: #222; margin: 0; }
h1 { font-size: 17pt; margin: 0 0 2pt; color: #12355b; line-height: 1.25; font-weight: 600; }
h2 { font-size: 13pt; color: #12355b; border-bottom: 2px solid #2a6f97; padding-bottom: 2pt; margin: 20pt 0 8pt; font-weight: 600; break-after: avoid; }
h3 { font-size: 11pt; color: #2a6f97; margin: 14pt 0 5pt; font-weight: 600; break-after: avoid; }
p { margin: 5pt 0 9pt; }
ul, ol { margin: 4pt 0 9pt; padding-left: 18pt; }
li { margin-bottom: 4pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt; font-size: 8.4pt; }
table.xs { font-size: 7.8pt; }
tr { break-inside: avoid; }
th { background: #12355b; color: #fff; text-align: left; padding: 4pt 5pt; font-weight: 600; }
tbody tr:nth-child(even) td { background: #f4f7fa; }
td { border-bottom: 0.5px solid #ddd; padding: 3pt 5pt; vertical-align: top; }
.ci { color: #777; font-size: 92%; }
code { font-family: Consolas, monospace; font-size: 92%; color: #2a6f97; }
figure { margin: 8pt auto 12pt; text-align: center; break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 8pt; color: #666; margin-top: 3pt; }
.row { display: flex; gap: 3%; align-items: flex-start; margin: 4pt 0; }
.ar { font-family: 'Traditional Arabic', 'Segoe UI', Arial, sans-serif; font-size: 9.5pt; direction: rtl; unicode-bidi: embed; }
.head { border-bottom: 3px solid #12355b; padding-bottom: 10pt; margin-bottom: 10pt; }
.head .course { color: #666; font-size: 9pt; margin-bottom: 4pt; }
.head .sub { color: #2a6f97; font-size: 10.5pt; margin-top: 3pt; }
.team { margin-top: 8pt; font-size: 10pt; }
.key { background: #eef4f9; border-left: 4px solid #2a6f97; padding: 6pt 10pt; margin: 12pt 0; }
b { color: #12355b; }
.exp { break-inside: auto; margin-bottom: 8pt; }
.refs li { font-size: 8.8pt; margin-bottom: 3pt; }
"""

doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Milestone 2 Report: Awlad Haretna</title><style>{css}</style></head><body>
<div class="head">
<div class="course">Natural Language Processing Course · Project Milestone 2 · December 2026</div>
<h1>Model Development, Experimental Evaluation and Error Analysis</h1>
<div class="sub">Awlad Haretna (<span dir="rtl" lang="ar">أولاد حارتنا</span>): authorship attribution of Arabic literary prose</div>
<div class="team"><b>Team:</b> Mohamed Kotb · Karim Ehab · Mazen Karim</div>
</div>

<h2>Team Members and Contributions</h2>
<table class="c"><thead><tr><th style="width:22%">Team Member</th><th>Contributions</th></tr></thead><tbody>
<tr><td>Mohamed Kotb</td><td>Milestone 1 pipeline and experiment code, notebook development, E2 analysis, error analysis, project leadership, and review of Milestone 2.</td></tr>
<tr><td>Mazen Karim</td><td>Pipeline reproduction, classical model descriptions, notebook development, E1/E5/E6 analysis, comparative analysis, and report assembly.</td></tr>
<tr><td>Karim Ehab</td><td>Transformer fine-tuning, multilingual-e5 embeddings, final experiment run, E3/E4 analysis, and evaluation metric justification.</td></tr>
</tbody></table>

<div class="key"><b>Summary.</b> We attribute ~150-word passages of Arabic literary prose to Tawfiq al-Hakim, Naguib Mahfouz or Taha Hussein.
Eight model families in {len(allp)} configurations were compared in six experiments, all on the same held-out <i>books</i>. The configuration
selected on validation, {code(BCFG)} (TF-IDF character 2–5-grams with logistic regression), reaches validation macro-F1 <b>{f3(bv.f1_macro)}</b> and test
accuracy <b>{f3(bt.accuracy)}</b>, macro-F1 <b>{ci(bt)}</b>. This compares with {f3(trt.f1_macro)} for a fine-tuned Arabic BERT, {f3(max(x.f1_macro for x in e5t.values()))} for
multilingual-e5 embeddings and {f3(maj.f1_macro)} for the majority baseline. More than half of its {n_err} test errors are passages not written in
the author's own voice: translations, quoted poetry or play scripts.</div>

<h2>1 · Task, data and protocol</h2>
<p><b>Task:</b> three-class authorship attribution of a paragraph-aligned passage of about 150 words. <b>Data</b> (Milestone 1): {len(df):,} passages from
{df.book_id.nunique()} books (al-Hakim 13, Mahfouz 10, Taha Hussein 13) taken from the Hindawi Foundation's free e-book editions, with at most 200 passages per book.
<b>Split by whole book:</b> train {nsp['train']:,} / validation {nsp['val']:,} / test {nsp['test']:,} passages; each book is in exactly one split (the test set has
3 + 2 + 3 books). <b>Protocol:</b> everything, including vocabulary, IDF weights and word vectors, is fitted on the training books. Models are <b>selected on validation macro-F1</b>
and the test books are scored once. All models use the same {nsp['test']:,} test passages. The notebook <code>Milestone2_Notebook.ipynb</code>
reproduces every number (Google Colab, T4 GPU).</p>

<h2>2 · Model development</h2>
<p>Each scikit-learn model is one <code>Pipeline</code> (<i>preprocess → represent → classify</i>), named by its three parts (e.g. <code>tfidf_char / raw / lr</code>).
The fine-tuned Transformer is trained separately on a GPU with the same split and merged into the same results table.</p>
{models}
<p><b>Rationale.</b> The <i>majority</i> model is the floor and exposes class imbalance (Taha Hussein has 49% of the test passages). <i>Naive Bayes</i> is the classic
text baseline. <i>Logistic regression</i> and the <i>linear SVM</i> are the standard strong models for sparse n-gram features, and stylometry research consistently finds them
hard to beat; class weighting handles the imbalance. The <i>MLP</i> tests whether non-linearity helps. <i>word2vec/fastText</i> provide learnt dense word representations
(fastText's sub-words suit Arabic morphology). <i>multilingual-e5</i> tests whether a modern pretrained sentence encoder carries style, and
<i>CAMeLBERT-MSA</i>, a BERT-base pretrained on Modern Standard Arabic and fine-tuned end-to-end, represents the state of the art for Arabic text classification.</p>
{side(reps, preps, 50)}

<h2>3 · Evaluation metrics</h2>
<ul>
<li><b>Macro-F1 (primary):</b> the classes are imbalanced (test: 577 / 311 / 300) and every author matters equally. Accuracy hides this: the majority
baseline has accuracy {f3(maj.accuracy)} but macro-F1 {f3(maj.f1_macro)}.</li>
<li><b>Macro precision and recall</b> show whether errors come from over-predicting or missing an author. <b>Accuracy</b> and <b>weighted F1</b> are reported for completeness.</li>
<li><b>95% bootstrap CI</b> of test macro-F1 (300 resamples). With ~1.2k test passages, differences below ~0.01 are often not significant.</li>
<li><b>Selection on validation F1 only</b>, so the test score is not optimistically biased by model selection.</li>
</ul>

<h2>4 · Experiments</h2>
<p>Six experiments, each with objective, setup, results and discussion; ★ marks the configuration selected overall.</p>
{exp_html}

<h2>5 · Comparative analysis</h2>
<p><b>All {len(allp)} implemented models and configurations</b>, ranked by validation macro-F1. Test columns are reported for information and were not used for selection.</p>
{overall}
{fig("m2_model_comparison.png", "Test macro-F1 with 95% CIs for E6 models plus the selected configuration (red).", 92)}
{side(fig("m2_confusion_best.png", "Selected model (TF-IDF char + LR)."), fig("m2_confusion_transformer.png", "Fine-tuned CAMeLBERT."), 49)}
<h3>Best model and justification</h3>
<p>The selected model is <b>{code(BCFG)}</b>, with the highest validation macro-F1 ({f3(bv.f1_macro)}) and test accuracy {f3(bt.accuracy)}, macro-F1 {ci(bt)}.
A few character variants (SVM, NB, normalised text) score marginally higher on test, but their intervals almost fully overlap. They are statistically
tied, and choosing them would mean selecting on the test set. We keep the validation choice for four reasons: (1) it has the best validation score; (2) it is tied with the best on test;
(3) it trains in about 11 s on a CPU, against {tr_min:.0f} min on a GPU for BERT; (4) it is interpretable, because its weights are character sequences. It is also the model the application uses.</p>
<p><b>Per-author results</b>: selected model (left) vs fine-tuned CAMeLBERT (right).</p>{per_author}
<h3>Why the models differ</h3>
<ul>
<li><b>Representation &gt; classifier.</b> Moving from words to character n-grams gains more than any change of classifier, while dense embeddings (fastText, e5)
lose 12–18 points whatever classifier sits on top.</li>
<li><b>Pretrained semantic models are not style models.</b> Frozen e5 is the weakest representation. Fine-tuning helps a lot (CAMeLBERT {f3(trt.f1_macro)} vs e5
{f3(max(x.f1_macro for x in e5t.values()))}), but with ~3k passages and 320-token inputs BERT still learns less about character-level habits than the n-gram model.
Its errors are concentrated on Taha Hussein (recall {f3(Rt[2])}; 35 of his passages go to Mahfouz).</li>
<li><b>Complementary errors.</b> The two models agree on {agree:.1%} of test passages but share only {both} of their errors (BERT {len(t_err)}, n-gram {len(b_err)}).
At least one of them is right on {either:.1%} of passages, which motivates an ensemble for Milestone 3.</li>
</ul>

<h2>6 · Error analysis</h2>
<p>We manually reviewed <b>all {n_err} test errors</b> of the selected model ({n_err / n_test:.1%} of {n_test:,} passages). For each case the table gives the expected → predicted author,
the confidence and top-two margin, a short excerpt (≤70 characters, for copyright reasons), the category, the likely cause, and whether the fine-tuned BERT got the same passage right (BERT ✓/✗).</p>
{table(["#", "true → predicted", "conf/margin", "excerpt", "category", "likely cause", "BERT"], err_rows, "xs")}
<h3>Error categories and suggested fixes</h3>
{table(["category", "errors", "share", "BERT right", "suggested improvement"], cat_rows, "c")}
{fig("m2_error_categories.png", "Manual error categories.", 80)}
{"<p><b>Confusions:</b> " + conf_pairs + ".</p><p><b>Concentration:</b> all errors are Taha Hussein or Mahfouz passages; no al-Hakim passage is misclassified. "
      f"Taha Hussein has the lowest recall ({f3(R[2])}) and al-Hakim the lowest precision ({f3(P[0])}).</p>"
      f"<p><b>Uncertainty:</b> {near} of {n_err} errors have a top-two margin below 0.15; only one has confidence above 0.7.</p>"}
<h3>Most frequent patterns</h3>
<ol>
<li><b>Text not in the author's own voice (15 of {n_err}).</b> These are <i>translated source text</i>, <i>play-script format</i> and <i>quoted poetry</i>. All 15 come from two Taha Hussein test books:
his Arabic translation of André Gide's <i>Oedipus</i> and <i>Theseus</i> (<span dir="rtl" lang="ar" class="ar">أوديب وثيسيوس</span>) and his study of al-Ma'arri
(<span dir="rtl" lang="ar" class="ar">تجديد ذكرى أبي العلاء</span>), which quotes long passages of verse. The words belong to Gide, al-Ma'arri or classical chroniclers, and the
“Name :” layout appears in training almost only in al-Hakim's plays. These are partly <b>annotation-level</b> problems: the book label is right, but the voice of the passage is someone else's.</li>
<li><b>Dialogue and colloquial speech (4):</b> Mahfouz passages of short, dash-led dialogue go to al-Hakim, whose training books are dramatic dialogue.</li>
<li><b>Topic/genre (3), domain terms (2), shared register (2):</b> Mahfouz's philosophical monologues on reason and instinct
(<span dir="rtl" lang="ar" class="ar">قلب الليل</span>) read like essays by the other two authors, and Islamic-history vocabulary carries little author signal.</li>
</ol>
<p><b>Improvements</b>, from cheapest: rule-based cleaning (strip speaker labels, footnote numbers and quoted verse); <b>abstain</b> when the margin is below ~0.15, or decide on several
passages together (E4 shows how quickly F1 rises with more text); flag translated books in the metadata; add more genres per author; and <b>ensemble</b> the n-gram model with
CAMeLBERT, which already corrects {len(b_err) - both} of these {n_err} errors.</p>
<p><b>Impact on the system.</b> Errors are rare ({n_err / n_test:.1%}) but systematic: they cluster on non-original text and dialogue and are biased toward al-Hakim and Mahfouz.
The same classifier is the “AI detective” in the application's guessing game and the style judge for the persona chatbots, so a bias toward al-Hakim on dialogue would make
an al-Hakim persona look more faithful than it is. The prototype should therefore show the margin and abstain on near-ties.</p>

<h2>7 · Limitations and next steps</h2>
<ul>
<li>The test set has 8 books, so a single unusual book (here the Gide translation) has a large effect on the scores. Labels are assigned per book, not per voice.</li>
<li>CAMeLBERT was trained once (seed 13), with inputs truncated to 320 tokens, so its run-to-run variance is not measured. The <code>tfidf_word / raw</code> tokenizer limitation is noted in E2.</li>
<li>Milestone 3: deploy the selected model with abstention in the prototype, add the cleaning rules above, and evaluate an n-gram + CAMeLBERT ensemble.</li>
</ul>

<h2>8 · References</h2>
<ol class="refs">
<li>Hindawi Foundation for Education and Culture. Free e-book editions of the works of Tawfiq al-Hakim, Naguib Mahfouz and Taha Hussein. https://www.hindawi.org</li>
<li>Inoue, G., Alhafni, B., Baimukan, N., Bouamor, H., Habash, N. (2021). The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models. WANLP @ EACL. Model: CAMeL-Lab/bert-base-arabic-camelbert-msa.</li>
<li>Wang, L., Yang, N., Huang, X., Jiao, B., Yang, L., Jiang, D., Majumder, R., Wei, F. (2022). Text Embeddings by Weakly-Supervised Contrastive Pre-training. arXiv:2212.03533. Model: intfloat/multilingual-e5-base.</li>
<li>Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT.</li>
<li>Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP: System Demonstrations.</li>
<li>Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP.</li>
<li>Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12, 2825–2830.</li>
<li>Řehůřek, R., Sojka, P. (2010). Software Framework for Topic Modelling with Large Corpora (gensim). LREC Workshop on New Challenges for NLP Frameworks.</li>
<li>Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. ICLR Workshop.</li>
<li>Bojanowski, P., Grave, E., Joulin, A., Mikolov, T. (2017). Enriching Word Vectors with Subword Information. TACL 5, 135–146.</li>
<li>Taghva, K., Elkhoury, R., Coombs, J. (2005). Arabic Stemming without a Root Dictionary. ITCC (ISRI stemmer, as implemented in NLTK).</li>
<li>Bird, S., Klein, E., Loper, E. (2009). Natural Language Processing with Python (NLTK). O'Reilly.</li>
<li>Stamatatos, E. (2009). A Survey of Modern Authorship Attribution Methods. JASIST 60(3), 538–556.</li>
<li>Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman &amp; Hall.</li>
<li>Gide, A. (1931/1946). <i>Œdipe</i>; <i>Thésée</i>. Arabic translation by Taha Hussein, <i>أوديب وثيسيوس</i> (one of the test books).</li>
</ol>
</body></html>"""
(out / "Milestone2_Report.html").write_text(doc, encoding="utf-8")
print("ok", len(allp), "configs")
