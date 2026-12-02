# Results

Dataset: 5,552 passages · 3 authors · 36 books. Split by whole book — train 3,033 / val 1,331 / test 1,188 passages. Configurations are ranked by **validation** macro-F1; test numbers are reported once, after selection. Metrics are macro-averaged over authors; the interval is a 95% bootstrap over test passages.

## Highlights

- **Best approach (chosen on validation books):** `tfidf_char / raw / lr` — val macro-F1 0.970; held-out test accuracy 0.978, macro-F1 0.977 (0.968–0.985).
- **Representations (E1):** best `tfidf_char` (F1 0.980), weakest `sbert:intfloat/multilingual-e5-base` (F1 0.820).
- **Leakage (E3):** a random passage split scores macro-F1 0.986 vs 0.980 on held-out books — inflation of +0.005.
- **Preprocessing (E2, tf-idf words):** best preset `stem` (F1 0.962); function words alone (style only, no content) reach F1 0.807.
- **Length (E4):** macro-F1 falls from 0.980 (full passage) to 0.882 with only the first 25 words.

## Overall comparison (all models / configurations)

| rank | exp | configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|---|---|
| 1 | E2 | ★ tfidf_char / raw / lr | 0.970 | 0.978 | 0.974 | 0.981 | 0.977 (0.968–0.985) |
| 2 | E6 | tfidf_char / norm / svm | 0.962 | 0.983 | 0.980 | 0.986 | 0.983 (0.975–0.990) |
| 3 | E5 | tfidf_char / norm / lr [char n-grams=(3, 6)] | 0.960 | 0.981 | 0.978 | 0.985 | 0.981 (0.973–0.988) |
| 4 | E5 | tfidf_char / norm / lr [char n-grams=(2, 4)] | 0.958 | 0.980 | 0.976 | 0.984 | 0.980 (0.971–0.987) |
| 5 | E1 | tfidf_char / norm / lr | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| 6 | E5 | tfidf_char / norm / lr [C=10] | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| 7 | E5 | tfidf_char / norm / lr [char n-grams=(2, 5)] | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| 8 | E5 | tfidf_char / norm / lr [C=100] | 0.957 | 0.978 | 0.973 | 0.983 | 0.978 (0.969–0.986) |
| 9 | E5 | tfidf_char / norm / lr [C=1] | 0.955 | 0.970 | 0.963 | 0.977 | 0.969 (0.960–0.979) |
| 10 | E6 | tfidf_char / norm / nb | 0.953 | 0.982 | 0.980 | 0.983 | 0.981 (0.974–0.989) |
| 11 | E5 | tfidf_char / norm / lr [char n-grams=(1, 3)] | 0.953 | 0.967 | 0.961 | 0.974 | 0.966 (0.956–0.977) |
| 12 | E6 | tfidf_word / tokens / nb | 0.951 | 0.978 | 0.974 | 0.977 | 0.975 (0.966–0.985) |
| 13 | E2 | tfidf_word / raw / lr | 0.950 | 0.962 | 0.957 | 0.959 | 0.956 (0.943–0.969) |
| 14 | E2 | tfidf_word / stem / lr | 0.948 | 0.965 | 0.958 | 0.967 | 0.962 (0.952–0.974) |
| 15 | E2 | tfidf_char / tokens / lr | 0.947 | 0.964 | 0.956 | 0.965 | 0.960 (0.949–0.972) |
| 16 | E6 | tfidf_word / tokens / mlp | 0.945 | 0.968 | 0.962 | 0.967 | 0.964 (0.952–0.976) |
| 17 | E6 | tfidf_word / tokens / svm | 0.942 | 0.970 | 0.964 | 0.968 | 0.966 (0.954–0.977) |
| 18 | E2 | tfidf_word / norm / lr | 0.942 | 0.960 | 0.953 | 0.961 | 0.956 (0.944–0.969) |
| 19 | E6 | tfidf_char / norm / mlp | 0.942 | 0.963 | 0.956 | 0.966 | 0.960 (0.948–0.971) |
| 20 | E5 | tfidf_char / norm / lr [C=0.1] | 0.940 | 0.965 | 0.957 | 0.973 | 0.965 (0.953–0.975) |
| 21 | E1 | tfidf_word / tokens / lr | 0.939 | 0.961 | 0.954 | 0.962 | 0.957 (0.946–0.969) |
| 22 | E6 | transformer:bert-base-arabic-camelbert-msa / norm / finetune | 0.933 | 0.949 | 0.939 | 0.961 | 0.948 (0.936–0.962) |
| 23 | E2 | tfidf_word / no_stopwords_stem / lr | 0.926 | 0.951 | 0.942 | 0.953 | 0.947 (0.932–0.961) |
| 24 | E2 | tfidf_word / no_stopwords / lr | 0.924 | 0.952 | 0.943 | 0.953 | 0.947 (0.933–0.958) |
| 25 | E1 | bow / tokens / lr | 0.904 | 0.925 | 0.912 | 0.929 | 0.919 (0.902–0.935) |
| 26 | E1 | w2v_avg / tokens / lr | 0.874 | 0.867 | 0.851 | 0.861 | 0.853 (0.834–0.877) |
| 27 | E6 | sbert:intfloat/multilingual-e5-base / norm / svm | 0.867 | 0.835 | 0.817 | 0.836 | 0.823 (0.799–0.842) |
| 28 | E1 | sbert:intfloat/multilingual-e5-base / norm / lr | 0.865 | 0.830 | 0.814 | 0.838 | 0.820 (0.798–0.841) |
| 29 | E6 | fasttext_avg / tokens / svm | 0.848 | 0.876 | 0.859 | 0.881 | 0.867 (0.845–0.888) |
| 30 | E1 | fasttext_avg / tokens / lr | 0.847 | 0.848 | 0.831 | 0.856 | 0.838 (0.814–0.857) |
| 31 | E2 | tfidf_word / function_words / lr | 0.843 | 0.816 | 0.801 | 0.823 | 0.807 (0.782–0.827) |
| 32 | E6 | fasttext_avg / tokens / mlp | 0.841 | 0.816 | 0.798 | 0.819 | 0.803 (0.781–0.825) |
| 33 | E6 | sbert:intfloat/multilingual-e5-base / norm / mlp | 0.834 | 0.847 | 0.832 | 0.858 | 0.840 (0.820–0.860) |
| 34 | E6 | tfidf_word / tokens / majority | 0.207 | 0.486 | 0.162 | 0.333 | 0.218 (0.210–0.227) |

## E1 · Text representations (logistic regression)

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| bow / tokens / lr | 0.904 | 0.925 | 0.912 | 0.929 | 0.919 (0.902–0.935) |
| tfidf_word / tokens / lr | 0.939 | 0.961 | 0.954 | 0.962 | 0.957 (0.946–0.969) |
| tfidf_char / norm / lr | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| w2v_avg / tokens / lr | 0.874 | 0.867 | 0.851 | 0.861 | 0.853 (0.834–0.877) |
| fasttext_avg / tokens / lr | 0.847 | 0.848 | 0.831 | 0.856 | 0.838 (0.814–0.857) |
| sbert:intfloat/multilingual-e5-base / norm / lr | 0.865 | 0.830 | 0.814 | 0.838 | 0.820 (0.798–0.841) |

## E2 · Preprocessing ablation

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_word / raw / lr | 0.950 | 0.962 | 0.957 | 0.959 | 0.956 (0.943–0.969) |
| tfidf_word / norm / lr | 0.942 | 0.960 | 0.953 | 0.961 | 0.956 (0.944–0.969) |
| tfidf_word / tokens / lr | 0.939 | 0.961 | 0.954 | 0.962 | 0.957 (0.946–0.969) |
| tfidf_word / no_stopwords / lr | 0.924 | 0.952 | 0.943 | 0.953 | 0.947 (0.933–0.958) |
| tfidf_word / stem / lr | 0.948 | 0.965 | 0.958 | 0.967 | 0.962 (0.952–0.974) |
| tfidf_word / no_stopwords_stem / lr | 0.926 | 0.951 | 0.942 | 0.953 | 0.947 (0.932–0.961) |
| tfidf_word / function_words / lr | 0.843 | 0.816 | 0.801 | 0.823 | 0.807 (0.782–0.827) |
| tfidf_char / raw / lr | 0.970 | 0.978 | 0.974 | 0.981 | 0.977 (0.968–0.985) |
| tfidf_char / norm / lr | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| tfidf_char / tokens / lr | 0.947 | 0.964 | 0.956 | 0.965 | 0.960 (0.949–0.972) |

## E3 · Leakage: held-out books vs random passage split

| configuration | evaluated on | acc | precision | recall | F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_char / norm / lr | test (held-out books) | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| tfidf_char / norm / lr | test (random passages) | 0.986 | 0.987 | 0.984 | 0.986 (0.978–0.993) |
| tfidf_word / tokens / lr | test (held-out books) | 0.961 | 0.954 | 0.962 | 0.957 (0.946–0.969) |
| tfidf_word / tokens / lr | test (random passages) | 0.983 | 0.985 | 0.981 | 0.983 (0.975–0.990) |

## E4 · Sensitivity (passage length at test time, training-set size)

| configuration | evaluated on | acc | precision | recall | F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_char / norm / lr | test (first 25 words) | 0.891 | 0.888 | 0.886 | 0.882 (0.863–0.900) |
| tfidf_char / norm / lr | test (first 50 words) | 0.943 | 0.935 | 0.948 | 0.940 (0.926–0.953) |
| tfidf_char / norm / lr | test (first 100 words) | 0.972 | 0.966 | 0.979 | 0.972 (0.961–0.981) |
| tfidf_char / norm / lr | test (full passage) | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| tfidf_char / norm / lr [train=10%] | test (train=10%) | 0.965 | 0.960 | 0.970 | 0.965 (0.954–0.974) |
| tfidf_char / norm / lr [train=25%] | test (train=25%) | 0.965 | 0.960 | 0.971 | 0.965 (0.954–0.975) |
| tfidf_char / norm / lr [train=50%] | test (train=50%) | 0.976 | 0.971 | 0.980 | 0.975 (0.966–0.983) |

## E5 · Hyper-parameters

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_char / norm / lr [C=0.1] | 0.940 | 0.965 | 0.957 | 0.973 | 0.965 (0.953–0.975) |
| tfidf_char / norm / lr [C=1] | 0.955 | 0.970 | 0.963 | 0.977 | 0.969 (0.960–0.979) |
| tfidf_char / norm / lr [C=10] | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| tfidf_char / norm / lr [C=100] | 0.957 | 0.978 | 0.973 | 0.983 | 0.978 (0.969–0.986) |
| tfidf_char / norm / lr [char n-grams=(1, 3)] | 0.953 | 0.967 | 0.961 | 0.974 | 0.966 (0.956–0.977) |
| tfidf_char / norm / lr [char n-grams=(2, 4)] | 0.958 | 0.980 | 0.976 | 0.984 | 0.980 (0.971–0.987) |
| tfidf_char / norm / lr [char n-grams=(2, 5)] | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| tfidf_char / norm / lr [char n-grams=(3, 6)] | 0.960 | 0.981 | 0.978 | 0.985 | 0.981 (0.973–0.988) |

## E6 · Model comparison

| configuration | val F1 | test acc | test precision | test recall | test F1 (95% CI) |
|---|---|---|---|---|---|
| tfidf_word / tokens / majority | 0.207 | 0.486 | 0.162 | 0.333 | 0.218 (0.210–0.227) |
| tfidf_char / norm / nb | 0.953 | 0.982 | 0.980 | 0.983 | 0.981 (0.974–0.989) |
| tfidf_char / norm / lr | 0.957 | 0.981 | 0.977 | 0.985 | 0.980 (0.972–0.988) |
| tfidf_char / norm / svm | 0.962 | 0.983 | 0.980 | 0.986 | 0.983 (0.975–0.990) |
| tfidf_char / norm / mlp | 0.942 | 0.963 | 0.956 | 0.966 | 0.960 (0.948–0.971) |
| tfidf_word / tokens / nb | 0.951 | 0.978 | 0.974 | 0.977 | 0.975 (0.966–0.985) |
| tfidf_word / tokens / lr | 0.939 | 0.961 | 0.954 | 0.962 | 0.957 (0.946–0.969) |
| tfidf_word / tokens / svm | 0.942 | 0.970 | 0.964 | 0.968 | 0.966 (0.954–0.977) |
| tfidf_word / tokens / mlp | 0.945 | 0.968 | 0.962 | 0.967 | 0.964 (0.952–0.976) |
| fasttext_avg / tokens / lr | 0.847 | 0.848 | 0.831 | 0.856 | 0.838 (0.814–0.857) |
| fasttext_avg / tokens / svm | 0.848 | 0.876 | 0.859 | 0.881 | 0.867 (0.845–0.888) |
| fasttext_avg / tokens / mlp | 0.841 | 0.816 | 0.798 | 0.819 | 0.803 (0.781–0.825) |
| sbert:intfloat/multilingual-e5-base / norm / lr | 0.865 | 0.830 | 0.814 | 0.838 | 0.820 (0.798–0.841) |
| sbert:intfloat/multilingual-e5-base / norm / svm | 0.867 | 0.835 | 0.817 | 0.836 | 0.823 (0.799–0.842) |
| sbert:intfloat/multilingual-e5-base / norm / mlp | 0.834 | 0.847 | 0.832 | 0.858 | 0.840 (0.820–0.860) |
| transformer:bert-base-arabic-camelbert-msa / norm / finetune | 0.933 | 0.949 | 0.939 | 0.961 | 0.948 (0.936–0.962) |
