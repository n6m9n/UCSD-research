"""Download a small dog-breed subset of ImageNet (via the Stanford Dogs mirror).

Stanford Dogs IS the dog portion of ImageNet (same WordNet synsets), so this is a
faithful "images from ImageNet" subset that is small and ungated. We stream the HF
dataset and keep only `--images-per-class` images for each of `--num-classes` breeds,
writing them as:

    data/raw/00_Golden_Retriever/img_000.jpg
    data/raw/01_Labrador_Retriever/img_000.jpg
    ...

Usage:
    python data/download_imagenet_subset.py --num-classes 16 --images-per-class 25
"""
import argparse
import os
import sys

# Allow running as a script (python data/download_imagenet_subset.py) by putting
# the project root on the path so `config` is importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset

from config import DEFAULT_BREEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-id", default="amaye15/stanford-dogs")
    p.add_argument("--num-classes", type=int, default=16)
    p.add_argument("--images-per-class", type=int, default=25)
    p.add_argument("--out", default="data/raw")
    p.add_argument("--breeds", nargs="*", default=None,
                   help="Override breed list (must match dataset class names).")
    args = p.parse_args()

    breeds = (args.breeds or DEFAULT_BREEDS)[: args.num_classes]
    if len(breeds) < args.num_classes:
        raise SystemExit(f"Only {len(breeds)} breeds configured; need "
                         f"{args.num_classes}. Edit DEFAULT_BREEDS in config.py.")

    print(f"Streaming {args.dataset_id} ...")
    ds = load_dataset(args.dataset_id, split="train", streaming=True)
    names = ds.features["label"].names  # ClassLabel index -> breed name

    missing = [b for b in breeds if b not in names]
    if missing:
        raise SystemExit(f"These breeds are not in the dataset: {missing}\n"
                         f"Available examples: {names[:10]} ...")

    # Map dataset label id -> our ordered folder name (with numeric prefix).
    label_to_dir = {}
    for i, b in enumerate(breeds):
        folder = f"{i:02d}_{b.replace(' ', '_')}"
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
        label_to_dir[names.index(b)] = (b, folder)

    counts = {b: 0 for b in breeds}
    per = args.images_per_class
    seen = 0
    for row in ds:
        seen += 1
        lbl = row["label"]
        if lbl not in label_to_dir:
            continue
        breed, folder = label_to_dir[lbl]
        if counts[breed] >= per:
            continue
        img = row["pixel_values"].convert("RGB")
        out_path = os.path.join(args.out, folder, f"img_{counts[breed]:03d}.jpg")
        img.save(out_path, "JPEG", quality=95)
        counts[breed] += 1
        if all(c >= per for c in counts.values()):
            break

    total = sum(counts.values())
    print(f"Scanned {seen} rows. Saved {total} images across {len(breeds)} breeds "
          f"-> {args.out}")
    for b in breeds:
        flag = "" if counts[b] >= per else "  <-- INCOMPLETE"
        print(f"  {counts[b]:3d}/{per}  {b}{flag}")


if __name__ == "__main__":
    main()
