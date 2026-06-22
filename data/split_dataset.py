"""Materialize a visible train/val split on disk.

Reads the download pool in `data/raw/<breed>/` and COPIES each breed's images into
`data/train/<breed>/` and `data/val/<breed>/` so the two sets are real, browsable
folders (not just an in-memory split). The split is deterministic: a per-class seeded
shuffle, so re-running gives the same partition.

    data/raw/00_Golden_Retriever/img_000.jpg   (pool: all 25)
    data/train/00_Golden_Retriever/...          (20 images)
    data/val/00_Golden_Retriever/...            (5 images)

Usage:
    python data/split_dataset.py                       # uses config defaults
    python data/split_dataset.py --val-fraction 0.2
"""
import argparse
import json
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config

_IMG_EXT = (".jpg", ".jpeg", ".png")


def _class_files(class_dir):
    return [f for f in sorted(os.listdir(class_dir))
            if f.lower().endswith(_IMG_EXT)]


def split_class(files, val_fraction, seed, class_name):
    """Deterministic (train_files, val_files) for one class."""
    files = list(files)
    random.Random(f"{seed}-{class_name}").shuffle(files)
    n_val = max(1, round(len(files) * val_fraction)) if files else 0
    return files[n_val:], files[:n_val]


def main():
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default=cfg.data_root)
    p.add_argument("--train", default=cfg.train_root)
    p.add_argument("--val", default=cfg.val_root)
    p.add_argument("--val-fraction", type=float, default=cfg.val_fraction)
    p.add_argument("--seed", type=int, default=cfg.seed)
    a = p.parse_args()

    classes = sorted(d for d in os.listdir(a.src)
                     if os.path.isdir(os.path.join(a.src, d)) and d[:2].isdigit())
    if not classes:
        raise SystemExit(f"No breed folders found in {a.src}. Run the downloader first.")

    # Fresh start so re-runs don't leave stale files.
    for root in (a.train, a.val):
        if os.path.isdir(root):
            shutil.rmtree(root)

    summary = {"val_fraction": a.val_fraction, "seed": a.seed, "classes": {}}
    n_tr = n_va = 0
    for c in classes:
        files = _class_files(os.path.join(a.src, c))
        tr, va = split_class(files, a.val_fraction, a.seed, c)
        os.makedirs(os.path.join(a.train, c), exist_ok=True)
        os.makedirs(os.path.join(a.val, c), exist_ok=True)
        for f in tr:
            shutil.copy2(os.path.join(a.src, c, f), os.path.join(a.train, c, f))
        for f in va:
            shutil.copy2(os.path.join(a.src, c, f), os.path.join(a.val, c, f))
        summary["classes"][c] = {"train": len(tr), "val": len(va)}
        n_tr += len(tr)
        n_va += len(va)

    with open("data/split.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Split {len(classes)} breeds from {a.src}")
    print(f"  train -> {a.train}   ({n_tr} images)")
    print(f"  val   -> {a.val}     ({n_va} images)")
    print(f"  summary -> data/split.json")
    for c in classes:
        e = summary["classes"][c]
        print(f"    {c:28s} train={e['train']:2d}  val={e['val']}")


if __name__ == "__main__":
    main()
