# Open-set attribution: saying "unknown author"

Model: `tfidf_char / norm / svm`. Rule: answer *unknown* when the top author's probability is below a threshold. The threshold is set on **validation passages of the known authors** so that 95% of them are still accepted; it is never tuned on the unknown passages used for testing.

Columns: **known accepted** = known-author test passages that get an answer; **acc if accepted** = how often that answer is right; **unknown rejected** = passages by other writers correctly answered "unknown"; **open-set F1** = macro-F1 over the known authors plus an *unknown* class; **AUROC** = how well confidence alone separates known from unknown (0.5 = chance).

## 1 · Leave-one-author-out (no extra data)

Each run holds out one author as the unknown writer and trains on the other 9. The held-out writer shares the corpus, era and register of the known ones, so this is a hard test.

| unknown_author | known_authors | n_known | n_unknown | auroc | known_accepted | known_acc_if_accepted | unknown_rejected | open_set_f1 |
|---|---|---|---|---|---|---|---|---|
| ahmad_amin | aqqad+gibran+hakim+haykal+mahfouz+manfaluti+mazini+rafii+taha_hussein | 2809 | 800 | 0.840 | 0.931 | 0.942 | 0.381 | 0.798 |
| aqqad | ahmad_amin+gibran+hakim+haykal+mahfouz+manfaluti+mazini+rafii+taha_hussein | 3009 | 400 | 0.884 | 0.949 | 0.921 | 0.438 | 0.831 |
| gibran | ahmad_amin+aqqad+hakim+haykal+mahfouz+manfaluti+mazini+rafii+taha_hussein | 3073 | 219 | 0.874 | 0.936 | 0.905 | 0.388 | 0.788 |
| hakim | ahmad_amin+aqqad+gibran+haykal+mahfouz+manfaluti+mazini+rafii+taha_hussein | 2909 | 731 | 0.869 | 0.937 | 0.902 | 0.369 | 0.775 |
| haykal | ahmad_amin+aqqad+gibran+hakim+mahfouz+manfaluti+mazini+rafii+taha_hussein | 2809 | 800 | 0.887 | 0.942 | 0.914 | 0.482 | 0.795 |
| mahfouz | ahmad_amin+aqqad+gibran+hakim+haykal+manfaluti+mazini+rafii+taha_hussein | 2898 | 611 | 0.768 | 0.930 | 0.902 | 0.342 | 0.768 |
| manfaluti | ahmad_amin+aqqad+gibran+hakim+haykal+mahfouz+mazini+rafii+taha_hussein | 3009 | 400 | 0.913 | 0.953 | 0.918 | 0.487 | 0.834 |
| mazini | ahmad_amin+aqqad+gibran+hakim+haykal+mahfouz+manfaluti+rafii+taha_hussein | 2882 | 727 | 0.908 | 0.930 | 0.916 | 0.554 | 0.808 |
| rafii | ahmad_amin+aqqad+gibran+hakim+haykal+mahfouz+manfaluti+mazini+taha_hussein | 2851 | 732 | 0.864 | 0.930 | 0.923 | 0.398 | 0.790 |
| taha_hussein | ahmad_amin+aqqad+gibran+hakim+haykal+mahfouz+manfaluti+mazini+rafii | 2632 | 1177 | 0.847 | 0.931 | 0.909 | 0.359 | 0.752 |

Average over the 10 runs: AUROC 0.865, known accepted 0.937, unknown rejected 0.420, open-set F1 0.794.

### Threshold sweep (mean over runs)

| keep_known_val | known_accepted | known_acc_if_accepted | unknown_rejected | open_set_f1 |
|---|---|---|---|---|
| 0.500 | 0.372 | 0.990 | 0.980 | 0.483 |
| 0.700 | 0.610 | 0.975 | 0.931 | 0.685 |
| 0.800 | 0.747 | 0.959 | 0.839 | 0.765 |
| 0.900 | 0.876 | 0.935 | 0.625 | 0.803 |
| 0.950 | 0.937 | 0.915 | 0.420 | 0.794 |
| 0.990 | 0.989 | 0.896 | 0.133 | 0.756 |
| 1.000 | 1.000 | 0.892 | 0.003 | 0.726 |
