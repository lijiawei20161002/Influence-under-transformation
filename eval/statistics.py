#!/usr/bin/env python3
import argparse, json
from collections import defaultdict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="eval_mteb_outputs.jsonl", help="path to saved predictions JSONL")
    args = ap.parse_args()

    golds, preds = [], []
    counts = defaultdict(int)
    corrects = defaultdict(int)

    with open(args.inp, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold, pred = r["gold"], r["pred"]
            golds.append(gold)
            preds.append(pred)
            counts[gold] += 1
            if gold == pred:
                corrects[gold] += 1

    print("Per-label accuracy:")
    for lab in sorted(counts.keys()):
        acc = corrects[lab] / counts[lab] if counts[lab] > 0 else 0.0
        print(f"{lab:10s}  n={counts[lab]:5d}  acc={acc:.4f}")

    overall = sum(corrects.values()) / sum(counts.values())
    print(f"\nOverall accuracy: {overall:.4f} (n={sum(counts.values())})")

if __name__ == "__main__":
    main()