#!/usr/bin/env python3
import argparse, re, json, csv, time
from datasets import load_dataset
from openai import OpenAI

def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())

def pick_labels_and_gold_accessor(data):
    """
    Prefer human-readable string labels if present (e.g., `label_text`).
    Otherwise fall back to ClassLabel metadata, else to raw column.
    Returns: (names: List[str], gold_of: callable(idx)->str)
    """
    cols = set(data.column_names)

    # 1) Prefer explicit text label columns
    if "label_text" in cols:
        names = sorted(set(data["label_text"]))
        def gold_of(i): return data[i]["label_text"]
        return names, gold_of

    if "labels" in cols and isinstance(data[0]["labels"], str):
        names = sorted(set(data["labels"]))
        def gold_of(i): return data[i]["labels"]
        return names, gold_of

    # 2) Try ClassLabel metadata (integer -> names)
    feat = data.features.get("label")
    if hasattr(feat, "names") and feat.names:
        names = list(feat.names)
        def gold_of(i): 
            idx = int(data[i]["label"])
            return names[idx]
        return names, gold_of

    # 3) Fallback: unique raw labels as strings
    uniq = sorted({data[i]["label"] for i in range(len(data))})
    names = [str(u) for u in uniq]
    def gold_of(i): return str(data[i]["label"])
    return names, gold_of

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000",
                    help="OpenAI-compatible base URL of vLLM (no /v1 suffix)")
    ap.add_argument("--model", default="Phi-3-mini-4k-instruct",
                    help="Must match vLLM --served-model-name")
    ap.add_argument("--split", default="test", choices=["train","validation","test"])
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=0.0, help="sleep seconds between items")
    ap.add_argument("--out", default="eval_outputs.jsonl", help="file to save predictions")
    ap.add_argument("--format", choices=["jsonl","csv"], default="jsonl")
    args = ap.parse_args()

    client = OpenAI(base_url=f"{args.base_url}/v1", api_key="EMPTY")

    ds = load_dataset("mteb/emotion")
    data = ds[args.split]
    names, gold_of = pick_labels_and_gold_accessor(data)
    print("Detected label set:", names)

    normmap = {norm(x): x for x in names}
    label_list = ", ".join(names)

    def ask_once(text: str):
        sys_msg = f"You are an emotion classifier. Respond with exactly one label from: {label_list}. Output only the label."
        user_msg = f"Text: {text}\nAnswer:"
        r = client.chat.completions.create(
            model=args.model,
            messages=[{"role":"system","content":sys_msg},
                      {"role":"user","content":user_msg}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        # vLLM should return choices; guard anyway
        if not getattr(r, "choices", None):
            # some servers put error in top-level fields
            try:
                return "unknown", json.dumps(r.__dict__, ensure_ascii=False)
            except Exception:
                return "unknown", str(r)
        content = r.choices[0].message.content or ""
        return content.strip(), content

    def ask(text: str):
        last_raw = ""
        for _ in range(args.retries):
            try:
                out, raw = ask_once(text)
                last_raw = raw
                # normalize to a valid label
                for lab in names:
                    if re.search(rf"\b{re.escape(lab)}\b", out, re.I):
                        return lab, raw
                nout = norm(out)
                for k, v in normmap.items():
                    if k in nout:
                        return v, raw
                return "unknown", raw
            except Exception as e:
                last_raw = f"[Exception] {type(e).__name__}: {e}"
                time.sleep(0.4)
        return "unknown", last_raw

    n = min(args.limit, len(data))
    results = []
    correct = 0
    for i in range(n):
        text = data[i]["text"]
        gold = gold_of(i)
        pred, raw = ask(text)
        correct += int(pred == gold)
        results.append({"idx": i, "text": text, "gold": gold, "pred": pred, "raw": raw})
        if (i+1) % 50 == 0 or i+1 == n:
            print(f"[{i+1}/{n}] acc={correct/(i+1):.4f}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    acc = correct / n if n else 0.0
    print(f"\nFinal accuracy on {args.split} (n={n}): {acc:.4f}")

    # Save to file
    if args.format == "jsonl":
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["idx","text","gold","pred","raw"])
            w.writeheader()
            w.writerows(results)

    print(f"Saved {len(results)} predictions to {args.out}")

if __name__ == "__main__":
    main()