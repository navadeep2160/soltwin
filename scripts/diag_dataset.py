"""Quick diagnostic — prints exact dataset structure."""
import torch

d = torch.load("/mnt/d/soltwin-data/processed/training_dataset.pt", map_location="cpu", weights_only=False)
t2 = d["tier2"]

print("=== TIER2 KEYS ===")
for k, v in t2.items():
    t = type(v).__name__
    if hasattr(v, "__len__"):
        print(f"  {k}: {t}, len={len(v)}")
    else:
        print(f"  {k}: {t}, value={v}")

print("\n=== MASKS ===")
for mk, mv in t2["masks"].items():
    t = type(mv).__name__
    if hasattr(mv, "__len__"):
        print(f"  {mk}: {t}, len={len(mv)}, sample={mv[:5] if hasattr(mv, '__getitem__') else mv}")
    else:
        print(f"  {mk}: {t}, value={mv}")

print("\n=== LABELS (first 20) ===")
print(t2["labels"][:20])

print("\n=== SEVERITIES (first 20) ===")
print(t2["severities"][:20])

print("\n=== SLOTS (first 20) ===")
print(t2["slots"][:20])

print("\n=== LABEL DIST PER SPLIT ===")
for mk, mv in t2["masks"].items():
    if hasattr(mv, "__len__") and len(mv) == len(t2["labels"]):
        mask_vals = list(mv)
        split_labels = [t2["labels"][i] for i, m in enumerate(mask_vals) if m]
        from collections import Counter
        c = Counter(split_labels)
        print(f"  {mk}: {dict(sorted(c.items()))}")