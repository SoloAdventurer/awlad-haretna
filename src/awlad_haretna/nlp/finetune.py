"""The 'advanced' model: fine-tune a pretrained Arabic BERT for author attribution.

    pip install -e ".[finetune]"
    python -m awlad_haretna.nlp.finetune --dataset data/processed/dataset.csv --epochs 3

Uses the SAME book-level train/val/test split as every other model and writes results in the same
schema, so `awlad-haretna experiments` merges them into the comparison table automatically.
A GPU is strongly recommended (a free Colab T4 is enough for ~5k passages).

NOTE: written against the standard transformers/torch APIs but NOT executed in the authoring
environment (no GPU / model hub access) — run it once on a small subset first (--limit 200).
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import result_row
from .preprocess import PRESETS, preprocess


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.csv"))
    ap.add_argument("--model", default="CAMeL-Lab/bert-base-arabic-camelbert-msa",
                    help="any Arabic BERT on the hub, e.g. aubmindlab/bert-base-arabertv02")
    ap.add_argument("--out", type=Path, default=Path("reports/results"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0, help="use only N passages per split (smoke test)")
    args = ap.parse_args()

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    df = pd.read_csv(args.dataset)
    prep = PRESETS["norm"]
    df["x"] = [preprocess(t, prep) for t in df["text"]]
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        parts = {s: d.sample(min(args.limit, len(d)), random_state=args.seed) for s, d in parts.items()}
    labels = sorted(df["author"].unique())
    l2i = {a: i for i, a in enumerate(labels)}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i
    ).to(device)

    def batches(d, shuffle):
        idx = np.random.permutation(len(d)) if shuffle else np.arange(len(d))
        for i in range(0, len(d), args.batch_size):
            part = d.iloc[idx[i:i + args.batch_size]]
            enc = tok(part["x"].tolist(), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
            yield {k: v.to(device) for k, v in enc.items()}, torch.tensor([l2i[a] for a in part["author"]]).to(device)

    def predict(d):
        model.eval()
        probs = []
        with torch.no_grad():
            for enc, _ in batches(d, shuffle=False):
                probs.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    counts = parts["train"]["author"].value_counts()
    weights = torch.tensor([len(parts["train"]) / (len(labels) * counts[a]) for a in labels], dtype=torch.float).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(parts["train"]) / args.batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best_f1, best_state, t0 = -1.0, None, time.time()
    from sklearn.metrics import f1_score

    for epoch in range(args.epochs):
        model.train()
        for enc, y in batches(parts["train"], shuffle=True):
            loss = loss_fn(model(**enc).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        pv = predict(parts["val"])
        f1 = f1_score(parts["val"]["author"], np.array(labels)[pv.argmax(1)], average="macro", zero_division=0)
        print(f"epoch {epoch + 1}/{args.epochs}  val macro-F1 = {f1:.3f}")
        if f1 > best_f1:
            best_f1, best_state = f1, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    secs = time.time() - t0

    short = args.model.split("/")[-1]
    config = f"transformer:{short} / norm / finetune"
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        d = parts[split]
        P = predict(d)
        pred = np.array(labels)[P.argmax(1)]
        rows.append(result_row(
            experiment="E6", config=config, representation=f"transformer:{short}", preprocess="norm",
            model="finetune", params=str(vars(args) | {"dataset": str(args.dataset), "out": str(args.out)}),
            split=split, y_true=d["author"].values, y_pred=pred, n_train=len(parts["train"]), fit_seconds=secs,
        ))
        srt = np.sort(P, axis=1)
        pd.DataFrame({
            "id": d["id"].values, "y_true": d["author"].values, "y_pred": pred,
            "confidence": P.max(1), "margin": srt[:, -1] - srt[:, -2],
        }).to_csv(args.out / ("transformer_predictions.csv" if split == "test" else "transformer_val_predictions.csv"),
                  index=False)
    pd.DataFrame(rows).to_csv(args.out / "transformer_results.csv", index=False)
    print(f"saved to {args.out}  (test macro-F1 = {rows[-1]['f1_macro']:.3f})")


if __name__ == "__main__":
    main()
