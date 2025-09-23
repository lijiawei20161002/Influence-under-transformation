#!/usr/bin/env python3
"""
Eval script for cardiffnlp/twitter-roberta-base-emotion (or similar).
Auto-detects label_text / ClassLabel / raw label columns and saves predictions to JSONL.
"""
import argparse, json, math
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def pick_labels_and_gold_accessor(ds_split):
    cols = set(ds_split.column_names)
    # 1) Prefer explicit text label column
    if "label_text" in cols:
        names = sorted(list({v for v in ds_split["label_text"]}))
        def gold_of(i): return ds_split[i]["label_text"]
        return names, gold_of

    # 2) Common alt name "labels" or "label_str"
    if "labels" in cols and isinstance(ds_split[0]["labels"], str):
        names = sorted(list({v for v in ds_split["labels"]}))
        def gold_of(i): return ds_split[i]["labels"]
        return names, gold_of

    # 3) ClassLabel metadata (int -> names)
    feat = ds_split.features.get("label")
    if feat is not None and hasattr(feat, "names") and feat.names:
        names = list(feat.names)
        def gold_of(i):
            idx = ds_split[i]["label"]
            # some datasets store ints as numpy types; ensure int
            return names[int(idx)]
        return names, gold_of

    # 4) Fallback: unique raw labels converted to strings
    uniq = sorted({ds_split[i]["label"] for i in range(len(ds_split))})
    names = [str(u) for u in uniq]
    def gold_of(i): return str(ds_split[i]["label"])
    return names, gold_of

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cardiffnlp/twitter-roberta-base-emotion")
    ap.add_argument("--split", default="test", choices=["train","validation","test"])
    ap.add_argument("--limit", type=int, default=None, help="Max examples (default: all)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--save", default="preds_roberta.jsonl")
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    print("Loading dataset...")
    ds = load_dataset("mteb/emotion")
    data = ds[args.split]
    if args.limit:
        n_total = min(args.limit, len(data))
    else:
        n_total = len(data)

    names, gold_of = pick_labels_and_gold_accessor(data)
    print("Detected label set:", names)

    print("Loading model/tokenizer:", args.model)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.to(device)
    model.eval()

    golds = []
    preds = []
    written = 0
    with open(args.save, "w", encoding="utf-8") as fout:
        for start in range(0, n_total, args.batch):
            end = min(start + args.batch, n_total)
            batch_texts = [data[i]["text"] for i in range(start, end)]
            # Tokenize
            enc = tok(batch_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            enc = {k: v.to(device) for k,v in enc.items()}
            with torch.no_grad():
                out = model(**enc)
                logits = out.logits
                yhat = logits.argmax(dim=-1).cpu().tolist()
            # Save
            for i, text in enumerate(batch_texts):
                idx = start + i
                gold = gold_of(idx)
                pred_label = names[yhat[i]] if yhat[i] < len(names) else str(yhat[i])
                rec = {"idx": idx, "text": text, "gold": gold, "pred": pred_label}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                golds.append(gold)
                preds.append(pred_label)
                written += 1
            # Progress
            acc = accuracy_score(golds, preds) if written > 0 else 0.0
            print(f"[{end}/{n_total}] running acc={acc:.4f}")

    print("\nFinished. Saved", written, "records to", args.save)
    print("Final accuracy:", accuracy_score(golds, preds))
    print("\nClassification report:")
    print(classification_report(golds, preds, labels=names, digits=4))
    print("\nConfusion matrix (rows=gold order):")
    cm = confusion_matrix(golds, preds, labels=names)
    print(cm.tolist())

if __name__ == "__main__":
    main()