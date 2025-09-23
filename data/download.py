from datasets import load_dataset
ds = load_dataset("mteb/emotion")   # auto-caches to ~/.cache/huggingface/datasets
print(ds)
print("Label names:", ds["train"][0])