# Results

Dataset: 15,570 passages · 10 authors · 90 books. Split by whole book — train 8,973 / val 3,388 / test 3,209 passages. Configurations are ranked by **validation** macro-F1; test numbers are reported once, after selection. Metrics are macro-averaged over authors; the interval is a 95% bootstrap over test passages.

## Highlights

- **Best approach (chosen on validation books):** `tfidf_char / norm / svm` — val macro-F1 0.880; held-out test accuracy 0.885, macro-F1 0.883 (0.873–0.895).
- **Representations (E1):** best `tfidf_char` (F1 0.857), weakest `sbert:intfloat/multilingual-e5-base` (F1 0.532).
- **Leakage (E3):** a random passage split scores macro-F1 0.958 vs 0.857 on held-out books — inflation of +0.101.
- **Preprocessing (E2, tf-idf words):** best preset `raw` (F1 0.838); function words alone (style only, no content) reach F1 0.535.
- **Length (E4):** macro-F1 falls from 0.857 (full passage) to 0.567 with only the first 25 words.

## Overall comparison (all models / configurations)

| rank | exp | configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|---|---|
| 1 | E6 | ★ tfidf_char / norm / svm | 0.880 | 0.885 | 0.888 | 0.883 | 0.883 (0.873–0.895) |
| 2 | E5 | tfidf_char / norm / lr [C=100] | 0.866 | 0.870 | 0.872 | 0.865 | 0.866 (0.855–0.878) |
| 3 | E5 | tfidf_char / norm / lr [char n-grams=(2, 4)] | 0.858 | 0.857 | 0.857 | 0.854 | 0.853 (0.842–0.865) |
| 4 | E6 | tfidf_word / tokens / svm | 0.855 | 0.865 | 0.871 | 0.859 | 0.862 (0.850–0.875) |
| 5 | E1 | tfidf_char / norm / lr | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| 6 | E5 | tfidf_char / norm / lr [C=10] | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| 7 | E5 | tfidf_char / norm / lr [char n-grams=(2, 5)] | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| 8 | E6 | tfidf_char / norm / mlp | 0.851 | 0.854 | 0.856 | 0.848 | 0.849 (0.837–0.861) |
| 9 | E2 | tfidf_word / stem / lr | 0.850 | 0.834 | 0.837 | 0.826 | 0.825 (0.813–0.838) |
| 10 | E5 | tfidf_char / norm / lr [char n-grams=(3, 6)] | 0.850 | 0.857 | 0.857 | 0.851 | 0.851 (0.840–0.864) |
| 11 | E2 | tfidf_char / raw / lr | 0.842 | 0.888 | 0.897 | 0.878 | 0.884 (0.873–0.895) |
| 12 | E2 | tfidf_char / tokens / lr | 0.841 | 0.842 | 0.843 | 0.838 | 0.837 (0.824–0.849) |
| 13 | E1 | tfidf_word / tokens / lr | 0.839 | 0.841 | 0.845 | 0.832 | 0.834 (0.820–0.846) |
| 14 | E5 | tfidf_char / norm / lr [char n-grams=(1, 3)] | 0.837 | 0.830 | 0.831 | 0.829 | 0.828 (0.815–0.841) |
| 15 | E2 | tfidf_word / norm / lr | 0.834 | 0.843 | 0.847 | 0.835 | 0.836 (0.823–0.850) |
| 16 | E5 | tfidf_char / norm / lr [C=1] | 0.834 | 0.823 | 0.818 | 0.824 | 0.818 (0.804–0.831) |
| 17 | E6 | tfidf_word / tokens / mlp | 0.832 | 0.841 | 0.854 | 0.829 | 0.835 (0.823–0.848) |
| 18 | E2 | tfidf_word / raw / lr | 0.828 | 0.842 | 0.855 | 0.833 | 0.838 (0.824–0.851) |
| 19 | E6 | tfidf_word / tokens / nb | 0.811 | 0.808 | 0.836 | 0.791 | 0.801 (0.786–0.816) |
| 20 | E2 | tfidf_word / no_stopwords_stem / lr | 0.789 | 0.763 | 0.763 | 0.752 | 0.751 (0.737–0.767) |
| 21 | E6 | tfidf_char / norm / nb | 0.782 | 0.779 | 0.813 | 0.744 | 0.760 (0.746–0.776) |
| 22 | E2 | tfidf_word / no_stopwords / lr | 0.780 | 0.783 | 0.789 | 0.770 | 0.773 (0.760–0.788) |
| 23 | E1 | bow / tokens / lr | 0.775 | 0.764 | 0.755 | 0.758 | 0.752 (0.738–0.766) |
| 24 | E5 | tfidf_char / norm / lr [C=0.1] | 0.766 | 0.721 | 0.708 | 0.738 | 0.711 (0.697–0.726) |
| 25 | E1 | w2v_avg / tokens / lr | 0.628 | 0.603 | 0.605 | 0.607 | 0.596 (0.576–0.611) |
| 26 | E6 | fasttext_avg / tokens / svm | 0.628 | 0.604 | 0.591 | 0.614 | 0.595 (0.578–0.612) |
| 27 | E1 | fasttext_avg / tokens / lr | 0.628 | 0.610 | 0.598 | 0.620 | 0.602 (0.584–0.617) |
| 28 | E6 | sbert:intfloat/multilingual-e5-base / norm / mlp | 0.624 | 0.574 | 0.557 | 0.564 | 0.555 (0.537–0.573) |
| 29 | E2 | tfidf_word / function_words / lr | 0.592 | 0.533 | 0.533 | 0.544 | 0.535 (0.520–0.551) |
| 30 | E1 | sbert:intfloat/multilingual-e5-base / norm / lr | 0.590 | 0.543 | 0.529 | 0.541 | 0.532 (0.516–0.552) |
| 31 | E6 | sbert:intfloat/multilingual-e5-base / norm / svm | 0.578 | 0.530 | 0.515 | 0.530 | 0.517 (0.497–0.534) |
| 32 | E6 | fasttext_avg / tokens / mlp | 0.566 | 0.568 | 0.561 | 0.575 | 0.562 (0.543–0.579) |
| 33 | E6 | tfidf_word / tokens / majority | 0.030 | 0.180 | 0.018 | 0.100 | 0.030 (0.029–0.032) |

## E1 · Text representations (logistic regression)

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| bow / tokens / lr | 0.775 | 0.764 | 0.755 | 0.758 | 0.752 (0.738–0.766) |
| tfidf_word / tokens / lr | 0.839 | 0.841 | 0.845 | 0.832 | 0.834 (0.820–0.846) |
| tfidf_char / norm / lr | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| w2v_avg / tokens / lr | 0.628 | 0.603 | 0.605 | 0.607 | 0.596 (0.576–0.611) |
| fasttext_avg / tokens / lr | 0.628 | 0.610 | 0.598 | 0.620 | 0.602 (0.584–0.617) |
| sbert:intfloat/multilingual-e5-base / norm / lr | 0.590 | 0.543 | 0.529 | 0.541 | 0.532 (0.516–0.552) |

## E2 · Preprocessing ablation

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_word / raw / lr | 0.828 | 0.842 | 0.855 | 0.833 | 0.838 (0.824–0.851) |
| tfidf_word / norm / lr | 0.834 | 0.843 | 0.847 | 0.835 | 0.836 (0.823–0.850) |
| tfidf_word / tokens / lr | 0.839 | 0.841 | 0.845 | 0.832 | 0.834 (0.820–0.846) |
| tfidf_word / no_stopwords / lr | 0.780 | 0.783 | 0.789 | 0.770 | 0.773 (0.760–0.788) |
| tfidf_word / stem / lr | 0.850 | 0.834 | 0.837 | 0.826 | 0.825 (0.813–0.838) |
| tfidf_word / no_stopwords_stem / lr | 0.789 | 0.763 | 0.763 | 0.752 | 0.751 (0.737–0.767) |
| tfidf_word / function_words / lr | 0.592 | 0.533 | 0.533 | 0.544 | 0.535 (0.520–0.551) |
| tfidf_char / raw / lr | 0.842 | 0.888 | 0.897 | 0.878 | 0.884 (0.873–0.895) |
| tfidf_char / norm / lr | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| tfidf_char / tokens / lr | 0.841 | 0.842 | 0.843 | 0.838 | 0.837 (0.824–0.849) |

## E3 · Leakage: held-out books vs random passage split

| configuration | evaluated on | acc | precision | recall | F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_char / norm / lr | test (held-out books) | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| tfidf_char / norm / lr | test (random passages) | 0.956 | 0.959 | 0.958 | 0.958 (0.951–0.966) |
| tfidf_word / tokens / lr | test (held-out books) | 0.841 | 0.845 | 0.832 | 0.834 (0.820–0.846) |
| tfidf_word / tokens / lr | test (random passages) | 0.941 | 0.944 | 0.939 | 0.942 (0.932–0.951) |

## E4 · Sensitivity (passage length at test time, training-set size)

| configuration | evaluated on | acc | precision | recall | F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_char / norm / lr | test (first 25 words) | 0.580 | 0.611 | 0.567 | 0.567 (0.551–0.585) |
| tfidf_char / norm / lr | test (first 50 words) | 0.706 | 0.709 | 0.694 | 0.692 (0.676–0.707) |
| tfidf_char / norm / lr | test (first 100 words) | 0.823 | 0.823 | 0.816 | 0.816 (0.803–0.829) |
| tfidf_char / norm / lr | test (full passage) | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| tfidf_char / norm / lr [train=10%] | test (train=10%) | 0.736 | 0.740 | 0.729 | 0.729 (0.714–0.743) |
| tfidf_char / norm / lr [train=25%] | test (train=25%) | 0.781 | 0.776 | 0.782 | 0.775 (0.760–0.787) |
| tfidf_char / norm / lr [train=50%] | test (train=50%) | 0.822 | 0.820 | 0.820 | 0.817 (0.803–0.829) |

## E5 · Hyper-parameters

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_char / norm / lr [C=0.1] | 0.766 | 0.721 | 0.708 | 0.738 | 0.711 (0.697–0.726) |
| tfidf_char / norm / lr [C=1] | 0.834 | 0.823 | 0.818 | 0.824 | 0.818 (0.804–0.831) |
| tfidf_char / norm / lr [C=10] | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| tfidf_char / norm / lr [C=100] | 0.866 | 0.870 | 0.872 | 0.865 | 0.866 (0.855–0.878) |
| tfidf_char / norm / lr [char n-grams=(1, 3)] | 0.837 | 0.830 | 0.831 | 0.829 | 0.828 (0.815–0.841) |
| tfidf_char / norm / lr [char n-grams=(2, 4)] | 0.858 | 0.857 | 0.857 | 0.854 | 0.853 (0.842–0.865) |
| tfidf_char / norm / lr [char n-grams=(2, 5)] | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| tfidf_char / norm / lr [char n-grams=(3, 6)] | 0.850 | 0.857 | 0.857 | 0.851 | 0.851 (0.840–0.864) |

## E6 · Model comparison

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_word / tokens / majority | 0.030 | 0.180 | 0.018 | 0.100 | 0.030 (0.029–0.032) |
| tfidf_char / norm / nb | 0.782 | 0.779 | 0.813 | 0.744 | 0.760 (0.746–0.776) |
| tfidf_char / norm / lr | 0.854 | 0.862 | 0.863 | 0.857 | 0.857 (0.846–0.869) |
| tfidf_char / norm / svm | 0.880 | 0.885 | 0.888 | 0.883 | 0.883 (0.873–0.895) |
| tfidf_char / norm / mlp | 0.851 | 0.854 | 0.856 | 0.848 | 0.849 (0.837–0.861) |
| tfidf_word / tokens / nb | 0.811 | 0.808 | 0.836 | 0.791 | 0.801 (0.786–0.816) |
| tfidf_word / tokens / lr | 0.839 | 0.841 | 0.845 | 0.832 | 0.834 (0.820–0.846) |
| tfidf_word / tokens / svm | 0.855 | 0.865 | 0.871 | 0.859 | 0.862 (0.850–0.875) |
| tfidf_word / tokens / mlp | 0.832 | 0.841 | 0.854 | 0.829 | 0.835 (0.823–0.848) |
| fasttext_avg / tokens / lr | 0.628 | 0.610 | 0.598 | 0.620 | 0.602 (0.584–0.617) |
| fasttext_avg / tokens / svm | 0.628 | 0.604 | 0.591 | 0.614 | 0.595 (0.578–0.612) |
| fasttext_avg / tokens / mlp | 0.566 | 0.568 | 0.561 | 0.575 | 0.562 (0.543–0.579) |
| sbert:intfloat/multilingual-e5-base / norm / lr | 0.590 | 0.543 | 0.529 | 0.541 | 0.532 (0.516–0.552) |
| sbert:intfloat/multilingual-e5-base / norm / svm | 0.578 | 0.530 | 0.515 | 0.530 | 0.517 (0.497–0.534) |
| sbert:intfloat/multilingual-e5-base / norm / mlp | 0.624 | 0.574 | 0.557 | 0.564 | 0.555 (0.537–0.573) |
