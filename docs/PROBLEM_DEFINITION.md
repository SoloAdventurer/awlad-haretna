# Problem definition

## Task
**Author attribution of Arabic literary prose.** Given a ~150-word passage from a novel, story or essay, predict which of *N* Arabic authors wrote it.
The labelled dataset and the classifiers built for this task also power an application: an interactive chatbot in which users talk to personas of the same authors (retrieval-augmented generation over their books). The classifier measures how close a persona's replies are to the real author's style.

## Why it matters
- Stylometry is a classic NLP problem and a good probe of what text representations capture (vocabulary vs. function words vs. sub-word style).
- Arabic adds real difficulty: rich morphology, optional diacritics, orthographic variants, a literary register that is close to a shared MSA across authors.
- Naive evaluation is misleading: random passage splits leak book-specific content (character names, plots). We test this explicitly.

## Objectives
1. **O1 – Dataset.** Build a documented, labelled corpus of ≥ 5,000 passages from Hindawi EPUBs with a leakage-safe (by-book) train/validation/test split.
2. **O2 – Representations.** Compare ≥ 4 text representations: traditional (BoW, TF-IDF word, TF-IDF char n-grams) and embedding-based (word2vec/fastText averages, pretrained multilingual sentence encoder).
3. **O3 – Models.** Compare a majority baseline, classical models (NB, LR, SVM, MLP) and an advanced fine-tuned Arabic transformer.
4. **O4 – Diagnosis.** Explain *why* approaches work and *when* they fail: preprocessing ablation, leakage, passage length, training size, hyper-parameters, categorised error analysis of ≥ 20 failures.
5. **O5 – Application.** Deploy the best classifier in a running demo and use it to score persona style fidelity.

## Research questions
- **RQ1.** Which representation + model identifies authors best on **unseen books**, and how much does an advanced model improve over classical ones?
- **RQ2.** Do models rely on **style** or on **content** (character names, topics)? Measured by: random-split vs held-out-book gap (E3), function-words-only preprocessing (E2).
- **RQ3.** Does retrieval (RAG) make a persona's replies stylistically closer to the real author than prompting alone, as judged by the classifier (`eval/style_fidelity.py`)?

## Hypotheses
- H1: character-level TF-IDF is a strong baseline for Arabic stylometry and competitive with pretrained embeddings.
- H2: a random passage split overstates accuracy relative to held-out books.
- H3: accuracy drops for short passages and dialogue-heavy passages.

## Evaluation
Accuracy, macro precision, macro recall, macro-F1 (primary), with 95 % bootstrap CIs over test passages. Model selection uses validation books only; test is reported once.
