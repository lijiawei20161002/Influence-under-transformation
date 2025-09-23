#!/usr/bin/env python3
import argparse, re, json, csv, time
from collections import defaultdict
from datasets import load_dataset
from openai import OpenAI

def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())

def pick_labels_and_gold_accessor(data):
    cols = set(data.column_names)
    # Prefer human-readable text labels if present
    if "label_text" in cols:
        names = sorted(set(data["label_text"]))
        def gold_of(i): return data[i]["label_text"]
        return names, gold_of
    if "labels" in cols and isinstance(data[0]["labels"], str):
        names = sorted(set(data["labels"]))
        def gold_of(i): return data[i]["labels"]
        return names, gold_of
    feat = data.features.get("label")
    if hasattr(feat, "names") and feat.names:
        names = list(feat.names)
        def gold_of(i):
            idx = int(data[i]["label"])
            return names[idx]
        return names, gold_of
    # Fallback
    uniq = sorted({data[i]["label"] for i in range(len(data))})
    names = [str(u) for u in uniq]
    def gold_of(i): return str(data[i]["label"])
    return names, gold_of

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000",
                    help="vLLM OpenAI-compatible base url (no /v1)")
    ap.add_argument("--model", default="Qwen2.5-3B-Instruct",
                    help="Must match vLLM --served-model-name")
    ap.add_argument("--split", default="test", choices=["train","validation","test"])
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--out-preds", default="qwen25_3b_mteb_preds.jsonl")
    ap.add_argument("--out-metrics", default="qwen25_3b_mteb_metrics.json")
    ap.add_argument("--confusion-csv", default=None,
                    help="Optional path to save confusion matrix CSV (gold,pred,count)")
    ap.add_argument("--fewshot", type=int, default=0,
                    help="How many few-shot examples to include in the prompt (0-4 good)")
    args = ap.parse_args()

    client = OpenAI(base_url=f"{args.base_url}/v1", api_key="EMPTY")

    # Load dataset
    ds = load_dataset("mteb/emotion")
    data = ds[args.split]
    names, gold_of = pick_labels_and_gold_accessor(data)
    print("Detected label set:", names)
    normmap = {norm(x): x for x in names}
    label_list = ", ".join(names)

    # Optional few-shot examples taken from the start of the split
    shots = []
    if args.fewshot > 0:
        k = min(args.fewshot, len(data))
        # pick k examples evenly across split to avoid same-label bias
        step = max(1, len(data)//k)
        picked = [i for i in range(0, step*k, step)]
        for i in picked:
            shots.append((data[i]["text"], gold_of(i)))

    def build_messages(text: str):
        sys_msg = f"You are an emotion classifier. Respond with exactly one label from: {label_list}. Output only the label."
        msgs = [{"role":"system","content":sys_msg}]
        if shots:
            examples = []
            for x, y in shots:
                examples.append(f"Text: {x}\nAnswer: {y}")
            few = "\n\n".join(examples)
            msgs.append({"role":"user","content": f"Examples:\n{few}"})
            msgs.append({"role":"assistant","content": "Understood. I will answer with exactly one label."})
        msgs.append({"role":"user","content": f"Text: {text}\nAnswer:"})
        return msgs

    def call_llm(text: str):
        last_raw = ""
        for _ in range(args.retries):
            try:
                r = client.chat.completions.create(
                    model=args.model,
                    messages=build_messages(text),
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                if not getattr(r, "choices", None):
                    return "unknown", json.dumps(getattr(r, "__dict__", {}), ensure_ascii=False)
                content = (r.choices[0].message.content or "").strip()
                # normalize to valid label
                for lab in names:
                    if re.search(rf"\b{re.escape(lab)}\b", content, re.I):
                        return lab, content
                nout = norm(content)
                for k, v in normmap.items():
                    if k in nout:
                        return v, content
                return "unknown", content
            except Exception as e:
                last_raw = f"[Exception] {type(e).__name__}: {e}"
                time.sleep(0.4)
        return "unknown", last_raw

    n = min(args.limit, len(data))
    correct = 0
    per_label_n = defaultdict(int)
    per_label_ok = defaultdict(int)
    conf = defaultdict(int)

    # Write predictions
    with open(args.out_preds, "w", encoding="utf-8") as fout:
        for i in range(n):
            text = data[i]["text"]
            gold = gold_of(i)
            pred, raw = call_llm(text)
            correct += int(pred == gold)
            per_label_n[gold] += 1
            if pred == gold:
                per_label_ok[gold] += 1
            conf[(gold, pred)] += 1

            rec = {"idx": i, "text": text, "gold": gold, "pred": pred, "raw": raw}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if (i+1) % 50 == 0 or i+1 == n:
                print(f"[{i+1}/{n}] acc={correct/(i+1):.4f}")
            if args.sleep > 0:
                time.sleep(args.sleep)

    overall = correct / n if n else 0.0
    per_label_acc = {lab: (per_label_ok[lab] / per_label_n[lab]) if per_label_n[lab] else 0.0
                     for lab in names}

    # Save metrics JSON
    metrics = {
        "split": args.split,
        "n": n,
        "overall_accuracy": overall,
        "per_label_accuracy": per_label_acc,
        "support": {lab: per_label_n[lab] for lab in names},
        "model": args.model,
        "fewshot": args.fewshot,
    }
    with open(args.out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nSaved predictions to {args.out_preds}")
    print(f"Saved metrics to {args.out_metrics}")
    print("Overall accuracy:", overall)
    print("Per-label accuracy:", per_label_acc)

    # Optional confusion matrix CSV
    if args.confusion_csv:
        with open(args.confusion_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["gold","pred","count"])
            for (g, p), c in sorted(conf.items()):
                w.writerow([g, p, c])
        print(f"Saved confusion matrix to {args.confusion_csv}")

if __name__ == "__main__":
    main()