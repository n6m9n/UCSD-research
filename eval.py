"""Evaluate a saved checkpoint on upright (0deg) vs inverted (180deg) test sets.

Usage:
    python eval.py --ckpt outputs/ckpt_stage16.pt --data data/raw
"""
import argparse

import torch

from config import Config
from data.dataset import build_loaders
from model import build_resnet50
from metrics import count_correct, accuracy_lost


@torch.no_grad()
def _acc(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        correct += count_correct(out, y)
        total += y.numel()
    return correct / max(1, total)


def main():
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default=cfg.data_root)
    p.add_argument("--no-foveation", action="store_true")
    p.add_argument("--logpolar", action="store_true",
                   help="must match how the checkpoint was trained (LPNet)")
    a = p.parse_args()

    cfg.data_root = a.data
    cfg.foveation = not a.no_foveation
    cfg.log_polar = a.logpolar
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(a.ckpt, map_location=device)
    n_classes = ckpt["num_classes"]
    model = build_resnet50(n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)

    _, _, up_loader, inv_loader = build_loaders(cfg, n_classes)
    up = _acc(model, up_loader, device)
    inv = _acc(model, inv_loader, device)

    print(f"checkpoint   : {a.ckpt}  ({n_classes} classes)")
    print(f"upright  (0) : {up:.4f}")
    print(f"inverted(180): {inv:.4f}")
    print(f"accuracy lost: {accuracy_lost(up, inv):.4f}")


if __name__ == "__main__":
    main()
