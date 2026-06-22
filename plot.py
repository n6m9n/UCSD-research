"""Reproduce the paper's two figures from outputs/metrics.csv.

  Graph 1 (Figure 3 style): train / upright / inverted accuracy vs epoch, with the
                            x-axis running continuously across stages.
  Graph 2 (Figure 4 style): percent accuracy lost vs number of classes.

Usage:
    python plot.py --metrics outputs/metrics.csv --out outputs/
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import accuracy_lost


def load(metrics_path):
    rows = []
    with open(metrics_path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "global_epoch": int(r["global_epoch"]),
                "stage": int(r["stage_classes"]),
                "stage_epoch": int(r["stage_epoch"]),
                "train": float(r["train_acc"]),
                "upright": float(r["upright_acc"]),
                "inverted": float(r["inverted_acc"]),
            })
    return rows


def graph1(rows, out_path):
    """Accuracy curves vs epoch (green=train, orange=upright, magenta=inverted)."""
    x = [r["global_epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, [r["train"] for r in rows], color="green", label="Training")
    ax.plot(x, [r["upright"] for r in rows], color="orange", label="Upright Val (0)")
    ax.plot(x, [r["inverted"] for r in rows], color="magenta", label="Inverted Val (180)")

    # Mark stage boundaries.
    seen = set()
    for r in rows:
        if r["stage"] not in seen:
            seen.add(r["stage"])
            ax.axvline(r["global_epoch"] - 0.5, color="grey", ls="--", lw=0.7)
            ax.text(r["global_epoch"], 1.01, f"{r['stage']} cls",
                    fontsize=8, color="grey")
    ax.set_xlabel("Epoch (continuous across stages)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy throughout progressive expertise training")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def graph3(rows, out_path):
    """Percent accuracy lost at EVERY epoch (the inversion effect during training)."""
    x = [r["global_epoch"] for r in rows]
    y = [accuracy_lost(r["upright"], r["inverted"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, color="crimson", label="Percent accuracy lost")
    ax.axhline(0, color="grey", lw=0.7)

    # Mark stage boundaries.
    seen = set()
    for r in rows:
        if r["stage"] not in seen:
            seen.add(r["stage"])
            ax.axvline(r["global_epoch"] - 0.5, color="grey", ls="--", lw=0.7)
            ax.text(r["global_epoch"], ax.get_ylim()[1], f"{r['stage']} cls",
                    fontsize=8, color="grey", va="top")
    ax.set_xlabel("Epoch (continuous across stages)")
    ax.set_ylabel("Percent Accuracy Lost  (Acc_up - Acc_inv) / Acc_up")
    ax.set_title("Inversion effect throughout training")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def graph2(rows, out_path):
    """Percent accuracy lost at the end of each stage vs number of classes."""
    last = {}
    for r in rows:
        last[r["stage"]] = r  # later epochs overwrite -> final epoch per stage
    stages = sorted(last)
    xs = stages
    ys = [accuracy_lost(last[s]["upright"], last[s]["inverted"]) for s in stages]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(xs, ys, "o-", color="crimson")
    ax.set_xlabel("Number of Categories")
    ax.set_ylabel("Percent Accuracy Lost")
    ax.set_ylim(0, 1.0)
    ax.set_title("Inversion effect vs visual expertise")
    ax.set_xticks(xs)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", default="outputs/metrics.csv")
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = load(a.metrics)
    if not rows:
        raise SystemExit(f"No rows in {a.metrics}")
    graph1(rows, os.path.join(a.out, "graph1_accuracy.png"))
    graph2(rows, os.path.join(a.out, "graph2_accuracy_lost.png"))
    graph3(rows, os.path.join(a.out, "graph3_accuracy_lost_vs_epoch.png"))


if __name__ == "__main__":
    main()
