#!/usr/bin/env python3
import argparse, json, random
from datasets import load_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset("mteb/emotion")
    # concat train + validation; use test only for final eval
    train_all = ds["train"].to_list() + ds["validation"].to_list()

    # resolve label strings
    names = ds["train"].features["label"].names if hasattr(ds["train"].features["label"], "names") else None
    def label_text(ex):
        if "label_text" in ex:
            return ex["label_text"]
        if names is not None:
            return names[int(ex["label"])]
        return str(ex["label"])

    # Build Alpaca-style records
    items = [{
        "instruction": "Classify the emotion of the text. Respond with exactly one label from: sadness, joy, love, anger, fear, surprise.",
        "input": ex["text"],
        "output": label_text(ex),
    } for ex in train_all]

    random.seed(args.seed)
    random.shuffle(items)
    n_val = max(1, int(len(items) * args.val_ratio))
    val, train = items[:n_val], items[n_val:]

    import os
    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.out_dir}/mteb_emotion_train.jsonl", "w") as f:
        for r in train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{args.out_dir}/mteb_emotion_val.jsonl", "w") as f:
        for r in val: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(train)} train and {len(val)} val to {args.out_dir}/")

if __name__ == "__main__":
    main()