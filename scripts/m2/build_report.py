"""Compact Milestone 2 report → HTML, then PDF with Edge headless.

usage: python build_report.py <repo> <results_dir> <out_dir>
results_dir = the unzipped m2_outputs.zip from the Colab run of Milestone2_Notebook.ipynb.
Without transformer_predictions.csv in results_dir the CAMeLBERT parts are marked as pending (draft build).
"""
import html
import json
import sys
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

repo, rdir, out = (Path(a) for a in sys.argv[1:4])
sys.path.insert(0, str(repo / "src"))
from awlad_haretna.nlp import m2_figures as F  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
FIG = out / "figures"
res = pd.read_csv(rdir / "all_results.csv")
HAS_TR = (rdir / "transformer_predictions.csv").exists()
if HAS_TR and not res["config"].str.startswith("transformer:").any() and (rdir / "transformer_results.csv").exists():
    res = pd.concat([res, pd.read_csv(rdir / "transformer_results.csv").assign(eligible=True)], ignore_index=True)
BEST = json.loads((rdir / "best_config.json").read_text(encoding="utf-8"))
BCFG = BEST["config"]
bp = pd.read_csv(rdir / "best_predictions.csv")
tp = pd.read_csv(rdir / "transformer_predictions.csv") if HAS_TR else None
df = pd.read_csv(repo / "data" / "processed" / "dataset.csv")
b_err = set(bp.id[bp.y_true != bp.y_pred])
manual = pd.read_csv(rdir / "error_analysis_manual.csv")
manual = manual[manual.id.isin(b_err) & ~manual.manual_category.isin(["(not reviewed)"]) & manual.manual_category.notna()]
F.all_figures(res, bp, BCFG, FIG, manual)
if HAS_TR:
    F.confusion(tp, FIG / "m2_confusion_transformer.png", "Confusion matrix · fine-tuned CAMeLBERT")

esc = html.escape
f3 = "{:.3f}".format
TR = "transformer:bert-base-arabic-camelbert-msa / norm / finetune"
E5 = "sbert:intfloat/multilingual-e5-base / norm"
PENDING = "<i>pending the Colab run</i>"
AUTH = [a for a in F.AUTHORS if a in set(df.author)]
NA = len(AUTH)
# the three-author Milestone 2 run (commit 7f0e854), for the "three → ten authors" comparison
OLD = {"best": 0.977, "leak": 0.005, "fw": 0.807, "w25": 0.882}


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


def ar(s):
    return f'<span dir="rtl" lang="ar" class="ar">{esc(s)}</span>'


def names(ids):
    ids = list(ids)
    return ", ".join(F.NAMES[a] for a in ids[:-1]) + f" and {F.NAMES[ids[-1]]}" if len(ids) > 1 else F.NAMES[ids[0]]


# ---------------------------------------------------------------- numbers
bv, bt = g(BEST["experiment"], BCFG, "val"), g(BEST["experiment"], BCFG)
e5v = {m: g("E6", f"{E5} / {m}", "val") for m in ("lr", "svm", "mlp")}
e5t = {m: g("E6", f"{E5} / {m}") for m in ("lr", "svm", "mlp")}
e5best = max(x.f1_macro for x in e5t.values())
maj = g("E6", "tfidf_word / tokens / majority")
fw = g("E2", "tfidf_word / function_words / lr")
e1 = {r: g("E1", c) for r, c in (("char", "tfidf_char / norm / lr"), ("word", "tfidf_word / tokens / lr"), ("bow", "bow / tokens / lr"),
                                  ("ft", "fasttext_avg / tokens / lr"), ("w2v", "w2v_avg / tokens / lr"))}
e2 = {k: (g("E2", c, "val").f1_macro, g("E2", c).f1_macro) for k, c in
      (("tokens", "tfidf_word / tokens / lr"), ("nosw", "tfidf_word / no_stopwords / lr"), ("stem", "tfidf_word / stem / lr"),
       ("craw", "tfidf_char / raw / lr"), ("cnorm", "tfidf_char / norm / lr"))}
e6c = {m: g("E6", f"tfidf_char / norm / {m}") for m in ("nb", "lr", "svm", "mlp")}
ftbest = max(g("E6", f"fasttext_avg / tokens / {m}").f1_macro for m in ("lr", "svm", "mlp"))
e4 = res[res.experiment == "E4"].set_index("split")["f1_macro"]
e5c = {c: g("E5", f"tfidf_char / norm / lr [C={c}]").f1_macro for c in ("0.1", "1", "10", "100")}
e5n = {r: g("E5", f"tfidf_char / norm / lr [char n-grams=({r})]").f1_macro for r in ("1, 3", "2, 4", "2, 5", "3, 6")}
e3 = res[res.experiment == "E3"]
e3v = {(r, s): e3[(e3.config.str.startswith(r)) & (e3.split == f"test ({s})")].f1_macro.iloc[0]
       for r in ("tfidf_char", "tfidf_word") for s in ("held-out books", "random passages")}
gap = {r: e3v[(r, "random passages")] - e3v[(r, "held-out books")] for r in ("tfidf_char", "tfidf_word")}
nsp = df.groupby("split").size()
nbk = df.groupby("split").book_id.nunique()
test_books = df[df.split == "test"].groupby("author").book_id.nunique().reindex(AUTH)
books = df.groupby("author").book_id.nunique().reindex(AUTH)
n_test = len(bp)
n_err = len(b_err)
P, R, F1, S = precision_recall_fscore_support(bp.y_true, bp.y_pred, labels=AUTH, zero_division=0)
f1a = pd.Series(F1, index=AUTH).sort_values()
hard, easy = list(f1a.index[:4]), list(f1a.index[::-1][:3])
errs = bp[bp.y_true != bp.y_pred]
top_pairs = errs.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False)
tiny = int((errs.margin < 0.05).sum())
titles = df.set_index("id")["title"]
book_err = (bp.assign(title=bp.id.map(titles), wrong=bp.y_true != bp.y_pred)
            .groupby(["y_true", "title"]).agg(n=("id", "size"), errors=("wrong", "sum")).reset_index())
book_err["rate"] = book_err.errors / book_err.n
book_err["to"] = [errs[(errs.y_true == r.y_true) & (errs.id.map(titles) == r.title)].y_pred.value_counts().index[0]
                  if r.errors else "" for r in book_err.itertuples()]
book_err = book_err.sort_values("errors", ascending=False)
top4 = book_err.head(4)
top4_share = top4.errors.sum() / n_err
if HAS_TR:
    trv, trt = g("E6", TR, "val"), g("E6", TR)
    Pt, Rt, F1t, _ = precision_recall_fscore_support(tp.y_true, tp.y_pred, labels=AUTH, zero_division=0)
    m = tp.merge(bp, on="id", suffixes=("_t", "_b"))
    t_err = set(tp.id[tp.y_true != tp.y_pred])
    both = len(t_err & b_err)
    either = ((m.y_pred_t == m.y_true_t) | (m.y_pred_b == m.y_true_b)).mean()
    agree = (m.y_pred_t == m.y_pred_b).mean()
    tr_min = trt.fit_seconds / 60
    tr_vs = ("above" if trt.f1_ci_lo > bt.f1_ci_hi else "below" if trt.f1_ci_hi < bt.f1_ci_lo else "statistically tied with")
    tr_ok = dict(zip(tp.id, tp.y_true == tp.y_pred, strict=True))

# ---------------------------------------------------------------- overall table
allp = pairs().sort_values("val_f1", ascending=False).drop_duplicates("config")
overall = table(
    ["#", "exp", "configuration", "val F1", "acc.", "prec.", "rec.", "w-F1", "test macro-F1 (95% CI)", "train s"],
    [[str(i), r.experiment, star(r.config), f3(r.val_f1), f3(r.accuracy), f3(r.precision_macro), f3(r.recall_macro),
      f3(r.f1_weighted), ci(r), f"{r.fit_seconds:.0f}"] for i, r in enumerate(allp.itertuples(), 1)], "c xs")

# ---------------------------------------------------------------- error tables
text = df.set_index("id")["text"]
err_rows = []
# up to 4 examples per category in the report; the notebook lists the whole sample
shown = manual.groupby("manual_category", sort=False).head(4)
for i, r in enumerate(shown.itertuples(), 1):
    ex = re.sub(r"\s+", " ", text.get(r.id, ""))[:70]
    row = [str(i), f"{F.NAMES[r.y_true]} → {F.NAMES[r.y_pred]}", f"{r.margin:.3f}", f"{ar(ex)}…",
           esc(r.manual_category), esc(r.likely_cause)]
    err_rows.append(row + (["✓" if tr_ok.get(r.id) else "✗"] if HAS_TR else []))
err_head = ["#", "true → predicted", "margin", "excerpt", "category", "likely cause"] + (["BERT"] if HAS_TR else [])
fixes = {
    "quoted / third-party text": "Detect and strip quotations (verse, tafsir, hadith, scripture) before prediction; abstain if little original text remains.",
    "topic: Islamic & historical scholarship": "Balance topics across authors in training; down-weight topical content words.",
    "genre: fiction vs. non-fiction": "Stratify the book split by genre so every author has fiction and non-fiction in training.",
    "shared register (essayists)": "Decide on several passages together, or abstain when the top-two margin is small.",
    "dialogue / colloquial speech": "Normalise dialogue markers; add dialogue-heavy text for every novelist to training.",
    "translated source text": "Flag translated books in the metadata and exclude them from attribution.",
}
vc = manual.manual_category.value_counts()
cat_rows = [[esc(c), str(n), f"{n / len(manual):.0%}"]
            + ([str(int(sum(tr_ok.get(i, False) for i in manual.id[manual.manual_category == c])))] if HAS_TR else [])
            + [esc(fixes.get(c, ""))] for c, n in vc.items()]
cat_head = ["category", "errors", "share"] + (["BERT right"] if HAS_TR else []) + ["suggested improvement"]
book_rows = [[F.NAMES[r.y_true], ar(r.title), f"{r.errors} / {r.n}", f"{r.rate:.0%}", F.NAMES.get(r.to, "")]
             for r in book_err[book_err.errors > 0].head(8).itertuples()]
pair_txt = ", ".join(f"{F.NAMES[a]} → {F.NAMES[b]} ({n})" for (a, b), n in top_pairs.head(6).items())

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
      "<i>CAMeL-Lab/bert-base-arabic-camelbert-msa</i> (110M); 3 epochs, batch 16, max len 320, AdamW lr 2e-5, wd 0.01, 10% warm-up, "
      "grad-clip 1.0, class-weighted loss, best epoch on val F1; "
      + (f"{tr_min:.1f} min on a Colab T4" if HAS_TR else "trained on a Colab T4")]], "c")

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

tr_e6 = (f"The fine-tuned <b>CAMeLBERT</b> scores validation {f3(trv.f1_macro)} / test {ci(trt)}, {tr_vs} the selected n-gram model."
         if HAS_TR else f"The fine-tuned CAMeLBERT result is {PENDING}.")
EXPS = [
    ("E1", "Text representations",
     "Which representation captures authorial style best when the classifier is fixed?",
     "Logistic regression (C = 10, balanced) on BoW, TF-IDF words, TF-IDF characters, averaged word2vec and fastText, and frozen e5 embeddings.",
     fig("m2_e1_representations.png", "E1: test macro-F1 by representation."),
     f"Character n-grams are best (test {f3(e1['char'].f1_macro)}), ahead of word TF-IDF ({f3(e1['word'].f1_macro)}) and counts "
     f"({f3(e1['bow'].f1_macro)}). Style lives in sub-word material: proclitics (و، ف، ب، ال), verb morphology, function words and punctuation, "
     f"and character n-grams capture all of it without a tokenizer. The pretrained e5 encoder is the <b>weakest</b> representation "
     f"(test {f3(e5t['lr'].f1_macro)}). It was trained to place texts with the <i>same meaning</i> close together, which is the opposite of "
     f"what attribution needs, since topic varies more within an author than between authors; its drop from validation "
     f"({f3(e5v['lr'].f1_macro)}) to test shows that it relies on book topics. Averaged word2vec/fastText vectors "
     f"({f3(e1['w2v'].f1_macro)} / {f3(e1['ft'].f1_macro)}) blur the frequency cues that separate authors."),
    ("E2", "Preprocessing ablation",
     "How does each Milestone 1 preprocessing step affect attribution, and does a style-only view work?",
     "TF-IDF words + LR under seven presets, and TF-IDF characters + LR under raw, norm and tokens.",
     fig("m2_e2_preprocessing.png", "E2: validation and test macro-F1 per preset."),
     f"Heavier preprocessing does not help. Removing stop-words lowers validation F1 from {f3(e2['tokens'][0])} to {f3(e2['nosw'][0])}, "
     f"because function words are strong style markers; stemming helps word features slightly ({f3(e2['stem'][0])}). With "
     f"<b>function words only</b> the model reaches {f3(fw.f1_macro)}, far above the majority baseline ({f3(maj.f1_macro)}) and chance "
     f"(1/{NA}), which shows that it learns style and not only topic. For character n-grams, <code>norm</code> has the better validation score "
     f"({f3(e2['cnorm'][0])} vs {f3(e2['craw'][0])}) while <code>raw</code> is higher on test ({f3(e2['craw'][1])} vs {f3(e2['cnorm'][1])}); "
     f"editors' diacritics and punctuation carry some signal, but not consistently across books. Known limitation: in "
     f"<code>tfidf_word / raw</code> the <code>\\w+</code> tokenizer splits words at diacritics."),
    ("E3", "Split protocol (leakage check)",
     "How much would a random passage split inflate the scores compared with our held-out-book split?",
     "The same two models trained and tested (a) train books → test books, (b) on a random passage split of identical size.",
     fig("m2_e3_leakage.png", "E3: held-out books vs random passages."),
     f"The random split inflates macro-F1 by <b>{gap['tfidf_char']:+.3f}</b> for characters ({f3(e3v[('tfidf_char', 'held-out books')])} → "
     f"{f3(e3v[('tfidf_char', 'random passages')])}) and {gap['tfidf_word']:+.3f} for words. A random split lets the model recognise the "
     f"<i>book</i> (its names, topics and editing) instead of the author. With three authors this inflation was only {OLD['leak']:+.3f}; with "
     f"ten authors who share topics and genres it is the difference between a near-perfect and an honest score. Every other result uses the book-level split."),
    ("E4", "Sensitivity: passage length and training size",
     "How much text is needed at prediction time, and how much training data?",
     "TF-IDF char + LR. (a) Test passages truncated to the first 25/50/100 words; (b) training on stratified 10/25/50% subsets.",
     fig("m2_e4_sensitivity.png", "E4: macro-F1 vs passage length (left) and training size (right)."),
     f"Length matters most: 25 words give {f3(e4['test (first 25 words)'])}, 50 give {f3(e4['test (first 50 words)'])}, 100 give "
     f"{f3(e4['test (first 100 words)'])} and the full passage {f3(e4['test (full passage)'])}. Training size matters too: 10% of the "
     f"training data gives {f3(e4['test (train=10%)'])}, 50% gives {f3(e4['test (train=50%)'])}. The curve is still rising at 100%, so "
     f"more books per author, and especially more <i>kinds</i> of books, would improve the model."),
    ("E5", "Hyper-parameters",
     "Tune and check the sensitivity of the character model's main hyper-parameters.",
     "TF-IDF char + LR: C ∈ {0.1, 1, 10, 100}; character n-gram range ∈ {(1,3), (2,4), (2,5), (3,6)}; selection on validation only.",
     fig("m2_e5_hyperparameters.png", "E5: macro-F1 vs C (left) and n-gram range (right)."),
     f"Regularisation matters: test macro-F1 rises from {f3(e5c['0.1'])} (C = 0.1) to {f3(e5c['1'])}, {f3(e5c['10'])} and {f3(e5c['100'])} "
     f"(C = 100). With ten classes the model needs a weak penalty to use many author-specific n-grams. Ranges with 4–5-grams beat (1,3) "
     f"({f3(e5n['2, 5'])} vs {f3(e5n['1, 3'])}) because they capture whole affixes and short function words; (2,4), (2,5) and (3,6) are "
     f"within each other's confidence intervals."),
    ("E6", "Model comparison",
     "Compare classifiers of increasing complexity, the pretrained models, and a trivial baseline.",
     "Majority baseline; NB/LR/SVM/MLP on TF-IDF char and word; LR/SVM/MLP on fastText and e5 embeddings; fine-tuned CAMeLBERT (GPU).",
     "",
     f"Every model is far above the majority baseline ({f3(maj.f1_macro)}). On character n-grams the <b>linear SVM</b> ({f3(e6c['svm'].f1_macro)}) "
     f"beats logistic regression ({f3(e6c['lr'].f1_macro)}) and Naive Bayes ({f3(e6c['nb'].f1_macro)}); the MLP ({f3(e6c['mlp'].f1_macro)}) adds "
     f"nothing and trains {e6c['mlp'].fit_seconds / e6c['svm'].fit_seconds:.0f}× longer, because the task is close to linearly separable in this space. "
     f"Dense embeddings stay 25–35 points behind whatever classifier sits on top (fastText ≤ {f3(ftbest)}, e5 ≤ {f3(e5best)}). " + tr_e6),
]
exp_html = ""
for k, t, obj, setup, figure, disc in EXPS:
    tbl = exp_tbl(k, (lambda c: star(c)) if k != "E6" else None)
    width = "96%" if k in ("E4", "E5") else "80%"  # charts get the full page width so they stay readable
    body = tbl + figure.replace('style="width:100%"', f'style="width:{width}"')
    exp_html += (f'<div class="exp"><h3>{k} · {t}</h3><p><b>Objective.</b> {obj} <b>Setup.</b> {setup}</p>'
                 f"{body}<p><b>Discussion.</b> {disc}</p></div>")

pa_head = ["author", "n-gram P", "n-gram R", "n-gram F1"] + (["BERT P", "BERT R", "BERT F1"] if HAS_TR else []) + ["test books", "test passages"]
per_author = table(pa_head, [[F.NAMES[a], f3(P[i]), f3(R[i]), f3(F1[i])]
                             + ([f3(Pt[i]), f3(Rt[i]), f3(F1t[i])] if HAS_TR else [])
                             + [str(int(test_books[a])), str(int(S[i]))] for i, a in enumerate(AUTH)], "c")
then_now = table(["", "3 authors", f"{NA} authors"],
                 [["best test macro-F1", f3(OLD["best"]), f3(bt.f1_macro)],
                  ["random-split inflation (E3, characters)", f"{OLD['leak']:+.3f}", f"{gap['tfidf_char']:+.3f}"],
                  ["function words only (E2)", f3(OLD["fw"]), f3(fw.f1_macro)],
                  ["first 25 words only (E4)", f3(OLD["w25"]), f3(e4["test (first 25 words)"])]], "c")
bert_cmp = (f"<p>{side(fig('m2_confusion_best.png', 'Selected model.'), fig('m2_confusion_transformer.png', 'Fine-tuned CAMeLBERT.'), 49)}</p>"
            if HAS_TR else fig("m2_confusion_best.png", f"Confusion matrix of the selected model ({esc(short(BCFG))}).", 78))
why_bert = (f"<li><b>Fine-tuning helps, but not enough.</b> CAMeLBERT ({f3(trt.f1_macro)}) is far above frozen e5 ({f3(e5best)}) and "
            f"{tr_vs} the n-gram model. With ~{nsp['train'] / 1000:.0f}k passages and 320-token inputs it learns less about character-level habits.</li>"
            f"<li><b>Complementary errors.</b> The two models agree on {agree:.1%} of test passages and both are wrong on {both} "
            f"(BERT makes {len(t_err)} errors, the n-gram model {n_err}). At least one of them is right on {either:.1%} of passages, which motivates an ensemble for Milestone 3.</li>"
            if HAS_TR else f"<li><b>CAMeLBERT</b> comparison: {PENDING}.</li>")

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
.draft { background: #fff4e5; border-left: 4px solid #d1495b; padding: 6pt 10pt; margin: 12pt 0; }
b { color: #12355b; }
.exp { break-inside: auto; margin-bottom: 8pt; }
.refs li { font-size: 8.8pt; margin-bottom: 3pt; }
"""

draft = ("" if HAS_TR else '<div class="draft"><b>Draft.</b> The fine-tuned CAMeLBERT results are not in this build yet; '
         "rebuild from the Colab run's <code>m2_outputs.zip</code> to fill them in.</div>")
summary_bert = f"{f3(trt.f1_macro)} for a fine-tuned Arabic BERT, " if HAS_TR else ""
author_list = ("Tawfiq al-Hakim, Naguib Mahfouz, Taha Hussein, Mustafa Lutfi al-Manfaluti, Gibran Khalil Gibran, Abbas Mahmoud al-Aqqad, "
               "Mustafa Sadiq al-Rafii, Ibrahim al-Mazini, Muhammad Husayn Haykal and Ahmad Amin")
book_counts = ", ".join(f"{F.NAMES[a]} {int(books[a])}" for a in AUTH)
test_counts = " / ".join(str(int(x)) for x in S)
genre_rows = table(
    ["author", "training books", "test book(s) with most errors", "mistaken for"],
    [["Haykal", "memoirs, biography, essays (all non-fiction)", f"{ar('زينب')} (his only novel)", "al-Manfaluti and al-Mazini (novelists)"],
     ["al-Manfaluti", "novels and short stories", f"{ar('النظرات')} (essays)", "Ahmad Amin (an essayist)"],
     ["Ahmad Amin", f"essays ({ar('فيض الخاطر')})", f"{ar('فجر الإسلام')} (Islamic intellectual history)", "al-Rafii and Haykal (Islamic scholarship and history)"],
     ["al-Mazini", "essays, travel, criticism (all non-fiction)", f"{ar('ثلاثة رجال وامرأة')}, {ar('إبراهيم الكاتب')} (novels)",
      "spread over novelists and essayists (Mahfouz, al-Hakim, al-Manfaluti, al-Rafii)"]], "c")

doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Milestone 2 Report: Awlad Haretna</title><style>{css}</style></head><body>
<div class="head">
<div class="course">Natural Language Processing Course · Project Milestone 2 · December 2026</div>
<h1>Model Development, Experimental Evaluation and Error Analysis</h1>
<div class="sub">Awlad Haretna (<span dir="rtl" lang="ar">أولاد حارتنا</span>): authorship attribution of Arabic literary prose</div>
<div class="team"><b>Team:</b> Mohamed Kotb · Karim Ehab · Mazen Karim</div>
</div>
{draft}
<h2>Team Members and Contributions</h2>
<table class="c"><thead><tr><th style="width:22%">Team Member</th><th>Contributions</th></tr></thead><tbody>
<tr><td>Mohamed Kotb</td><td>Milestone 1 pipeline and experiment code, notebook development, E2 analysis, error analysis, project leadership, and review of Milestone 2.</td></tr>
<tr><td>Mazen Karim</td><td>Pipeline reproduction, classical model descriptions, notebook development, E1/E5/E6 analysis, comparative analysis, and report assembly.</td></tr>
<tr><td>Karim Ehab</td><td>Transformer fine-tuning, multilingual-e5 embeddings, final experiment run, E3/E4 analysis, and evaluation metric justification.</td></tr>
</tbody></table>

<div class="key"><b>Summary.</b> We attribute ~150-word passages of Arabic literary prose to one of <b>{NA} writers</b> of the late 19th and
20th century. Eight model families in {len(allp)} configurations were compared in six experiments, all on the same held-out <i>books</i>.
The configuration selected on validation, {code(BCFG)} (TF-IDF character 2–5-grams with a linear SVM), reaches validation macro-F1
<b>{f3(bv.f1_macro)}</b> and test accuracy <b>{f3(bt.accuracy)}</b>, macro-F1 <b>{ci(bt)}</b>. This compares with {summary_bert}{f3(e5best)} for
multilingual-e5 embeddings and {f3(maj.f1_macro)} for the majority baseline. {names(easy)} are recognised almost perfectly (test F1 ≥ {f3(f1a[easy[-1]])}); the
essayists {names(hard)} are hardest ({f3(f1a[hard[0]])}–{f3(f1a[hard[-1]])}). {top4_share:.0%} of the {n_err} test errors come from four test books whose genre or topic matches <i>another</i> author's
training books better than their own author's.</div>

<h2>1 · Task, data and protocol</h2>
<p><b>Task:</b> {NA}-class authorship attribution of a paragraph-aligned passage of about 150 words. The authors are {author_list}.
<b>Data:</b> {len(df):,} passages from {df.book_id.nunique()} books ({book_counts}) taken from the Hindawi Foundation's free e-book editions,
with at most 200 passages per book. Books an author did not write in Arabic (five Gibran books translated from English by Antonios Bashir),
poetry collections and one 2,500-word article were excluded. <b>Split by whole book:</b> train {nsp['train']:,} / validation {nsp['val']:,} /
test {nsp['test']:,} passages from {nbk['train']} / {nbk['val']} / {nbk['test']} books; each book is in exactly one split, and every author has
at least one book in each. <b>Protocol:</b> everything, including vocabulary, IDF weights and word vectors, is fitted on the training books.
Models are <b>selected on validation macro-F1</b> and the test books are scored once. All models use the same {nsp['test']:,} test passages.
The notebook <code>Milestone2_Notebook.ipynb</code> reproduces every number (Google Colab, T4 GPU).</p>

<h2>2 · Model development</h2>
<p>Each scikit-learn model is one <code>Pipeline</code> (<i>preprocess → represent → classify</i>), named by its three parts (e.g. <code>tfidf_char / norm / svm</code>).
The fine-tuned Transformer is trained separately on a GPU with the same split and merged into the same results table.</p>
{models}
<p><b>Rationale.</b> The <i>majority</i> model is the floor and exposes class imbalance. <i>Naive Bayes</i> is the classic text baseline.
<i>Logistic regression</i> and the <i>linear SVM</i> are the standard strong models for sparse n-gram features, and stylometry research consistently finds them
hard to beat; class weighting handles the imbalance. The <i>MLP</i> tests whether non-linearity helps. <i>word2vec/fastText</i> provide learnt dense word representations
(fastText's sub-words suit Arabic morphology). <i>multilingual-e5</i> tests whether a modern pretrained sentence encoder carries style, and
<i>CAMeLBERT-MSA</i>, a BERT-base pretrained on Modern Standard Arabic and fine-tuned end-to-end, represents the state of the art for Arabic text classification.</p>
{side(reps, preps, 50)}

<h2>3 · Evaluation metrics</h2>
<ul>
<li><b>Macro-F1 (primary):</b> the classes are imbalanced (test passages per author: {test_counts}) and every author matters equally. Accuracy
hides this: the majority baseline has accuracy {f3(maj.accuracy)} but macro-F1 {f3(maj.f1_macro)}.</li>
<li><b>Macro precision and recall</b> show whether errors come from over-predicting or missing an author. <b>Accuracy</b> and <b>weighted F1</b> are reported for completeness.</li>
<li><b>95% bootstrap CI</b> of test macro-F1 (300 resamples). With ~{n_test / 1000:.1f}k test passages, differences below ~0.02 are often not significant.</li>
<li><b>Selection on validation F1 only</b>, so the test score is not optimistically biased by model selection.</li>
</ul>

<h2>4 · Experiments</h2>
<p>Six experiments, each with objective, setup, results and discussion; ★ marks the configuration selected overall.</p>
{exp_html}

<h2>5 · Comparative analysis</h2>
<p><b>All {len(allp)} implemented models and configurations</b>, ranked by validation macro-F1. Test columns are reported for information and were not used for selection.</p>
{overall}
{fig("m2_model_comparison.png", "Test macro-F1 with 95% CIs for E6 models plus the selected configuration (red).", 92)}
{bert_cmp}
<h3>Best model and justification</h3>
<p>The selected model is <b>{code(BCFG)}</b>, with the highest validation macro-F1 ({f3(bv.f1_macro)}) and test accuracy {f3(bt.accuracy)}, macro-F1 {ci(bt)}.
<code>tfidf_char / raw / lr</code> from E2 scores the same on test ({f3(e2['craw'][1])}) but clearly lower on validation ({f3(e2['craw'][0])}); choosing it
would mean selecting on the test set, and the intervals overlap. We keep the validation choice for four reasons: (1) it has the best validation score;
(2) it is tied with the best on test; (3) it trains in about {bv.fit_seconds:.0f} s on a CPU{f", against {tr_min:.0f} min on a GPU for BERT" if HAS_TR else ""};
(4) it is interpretable, because its weights are character sequences. It is also the model the application uses.</p>
<p><b>Per-author results</b> of the selected model{" (left) vs fine-tuned CAMeLBERT (right)" if HAS_TR else ""}:</p>{per_author}
<h3>Why the models differ</h3>
<ul>
<li><b>Representation &gt; classifier.</b> Moving from words to character n-grams gains more than most changes of classifier, while dense embeddings (fastText, e5)
lose 25–35 points whatever classifier sits on top.</li>
<li><b>Pretrained semantic models are not style models.</b> Frozen e5 is the weakest representation: it encodes what a passage is about, not how it is written.</li>
{why_bert}
<li><b>Distinctive voices are easy, essayists are hard.</b> {names(easy)} reach test F1 of {f3(f1a[easy[-1]])} or more; {names(hard)} are the
lowest ({f3(f1a[hard[0]])}–{f3(f1a[hard[-1]])}). The essayists share topics (Islam, reform, literature, society) and a didactic register.</li>
</ul>
<h3>From three to ten authors</h3>
<p>Milestone 2 was first run with three authors. Adding seven more makes every number harder, and makes the protocol matter more:</p>
{then_now}

<h2>6 · Error analysis</h2>
<p>The selected model makes <b>{n_err} errors</b> on {n_test:,} test passages ({n_err / n_test:.1%}). They are not spread evenly: four test books account for
{top4_share:.0%} of them.</p>
{table(["author", "test book", "errors / passages", "error rate", "most often mistaken for"], book_rows, "c")}
<p><b>Most frequent confusions:</b> {pair_txt}. <b>Uncertainty:</b> {tiny} of {n_err} errors have a top-two margin below 0.05; the model is unsure exactly where it fails.</p>
<p>We manually reviewed a <b>stratified sample of {len(manual)} errors</b>, drawn in proportion to the books where errors occur, with at least one from every
book that has an error. For each case the table gives the expected → predicted author, the top-two margin, a short excerpt (≤70 characters, for copyright reasons),
the category and the likely cause (up to four examples per category; the notebook lists all {len(manual)}){", and whether the fine-tuned BERT got the same passage right (BERT ✓/✗)" if HAS_TR else ""}.</p>
{table(err_head, err_rows, "xs")}
<h3>Error categories and suggested fixes</h3>
{table(cat_head, cat_rows, "c")}
{fig("m2_error_categories.png", f"Manual error categories (sample of {len(manual)} errors).", 80)}
<h3>Most frequent patterns</h3>
<ol>
<li><b>Genre, not author.</b> The book-level split assigns books at random, so for four authors one genre or field landed only in the test set.
The model then attributes the passage to an author whose <i>training</i> books are in that genre:</li>
</ol>
{genre_rows}
<ol start="2">
<li><b>Quoted and third-party text ({vc.get("quoted / third-party text", 0)} of {len(manual)}).</b> Classical tafsir and hadith in al-Aqqad's
{ar("المرأة في القرآن")}, scripture in Gibran, al-Ma'arri's verse in Taha Hussein's study and classical anecdotes in Ahmad Amin. The words are not the
author's; religious quotation pulls passages toward al-Rafii, whose training books quote the Qur'an and classical prose heavily.</li>
<li><b>Topic: Islamic and historical scholarship ({vc.get("topic: Islamic & historical scholarship", 0)}).</b> Hadith compilation, sects, usul and
Fatimid history carry little author signal, and in training this vocabulary belongs mostly to al-Rafii ({ar("إعجاز القرآن")},
{ar("تاريخ آداب العرب")}) and Haykal ({ar("الصديق أبو بكر")}).</li>
<li><b>Shared essay register ({vc.get("shared register (essayists)", 0)}).</b> Moral and social essays by al-Manfaluti, al-Rafii and Taha Hussein are
close to Ahmad Amin's and al-Mazini's.</li>
<li><b>Dialogue ({vc.get("dialogue / colloquial speech", 0)}) and translation ({vc.get("translated source text", 0)}).</b> Short dialogue turns
from al-Mazini's novels go to Mahfouz or al-Hakim; Taha Hussein's translation of Gide (<span dir="rtl" lang="ar" class="ar">أوديب وثيسيوس</span>) is in Gide's voice.</li>
</ol>
<p><b>Improvements</b>, from cheapest: <b>stratify the split by genre</b> so every author has fiction and non-fiction in training where they wrote both;
strip quotations (verse, tafsir, scripture) before prediction; <b>abstain</b> when the margin is small, or decide on several passages together
(E4 shows how quickly F1 rises with more text); exclude translated books; and add more books per author (E4b is still rising){", and ensemble the n-gram model with CAMeLBERT" if HAS_TR else ""}.</p>
<p><b>Impact on the system.</b> The same classifier is the “AI detective” in the application's guessing game and the style judge for the persona chatbots.
A persona that talks about Islam or Arabic eloquence will drift toward al-Rafii in the detective's eyes, and an essayist persona can be mistaken for another
essayist. The prototype should therefore show the margin, abstain on near-ties, and judge style over several answers rather than one.</p>

<h2>7 · Limitations and next steps</h2>
<ul>
<li>The test set has {nbk['test']} books; al-Aqqad, Gibran and al-Manfaluti have a single test book each, so their scores describe one book.</li>
<li>The error categories come from a sample of {len(manual)} of {n_err} errors, reviewed by one annotator.</li>
<li>CAMeLBERT was trained once (seed 13), with inputs truncated to 320 tokens, so its run-to-run variance is not measured. The <code>tfidf_word / raw</code> tokenizer limitation is noted in E2.</li>
<li>Milestone 3: genre-stratified split, quotation stripping, abstention in the prototype{", and an n-gram + CAMeLBERT ensemble" if HAS_TR else ""}.</li>
</ul>

<h2>8 · References</h2>
<ol class="refs">
<li>Hindawi Foundation for Education and Culture. Free e-book editions of the works of {author_list}. https://www.hindawi.org</li>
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
print("ok", len(allp), "configs", "" if HAS_TR else "(draft: no transformer results)")
