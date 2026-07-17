"""Progressive expertise training (paper §3.1).

Trains ResNet50 over a growing number of dog-breed classes (4 -> 8 -> 16), 40 epochs
per stage. Weights carry forward between stages (each stage pretrains the next); only
the classifier head is expanded. After every epoch we record train / upright(0deg) /
inverted(180deg) accuracy to outputs/metrics.csv.

Usage:
    python train.py                          # full POC: stages 4 8 16, 40 epochs each
    python train.py --smoke                  # 2 epochs/stage, quick run-through
    python train.py --stages 4 8 --epochs 10 --no-foveation
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn

from config import Config
from data.dataset import build_loaders
from model import build_resnet50, expand_classifier
from metrics import count_correct, accuracy_lost


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, amp):
    model.train()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        # x: (B, num_crops, C, H, W) -> flatten crops into the batch dimension.
        b, ncrop = x.shape[0], x.shape[1]
        x = x.view(b * ncrop, *x.shape[2:]).to(device, non_blocking=True)
        y = y.repeat_interleave(ncrop).to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.autocast(device_type=device, enabled=amp):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        correct += count_correct(out, y)
        total += y.numel()
        loss_sum += loss.item() * y.numel()
    return correct / max(1, total), loss_sum / max(1, total)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        correct += count_correct(out, y)
        total += y.numel()
    return correct / max(1, total)


def main():
    cfg = Config()
    p = argparse.ArgumentParser(description=__doc__)
    # Laptop-friendly defaults (fit a 4 GB GPU). Use --batch-size 48 on the cluster.
    p.add_argument("--stages", type=int, nargs="+", default=list(cfg.stages))
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=cfg.lr)
    p.add_argument("--data", default=cfg.data_root)
    p.add_argument("--out", default=None,
                   help="output dir (default: outputs, or outputs_lpnet with --logpolar)")
    p.add_argument("--no-foveation", action="store_true")
    p.add_argument("--logpolar", action="store_true",
                   help="add the log-polar transform (this makes it LPNet)")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--smoke", action="store_true", help="2 epochs/stage for a quick run")
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--pretrained", action="store_true", help="use pretrained ResNet50 weights")
    a = p.parse_args()

    cfg.stages = tuple(a.stages)
    cfg.epochs = 2 if a.smoke else a.epochs
    cfg.batch_size = a.batch_size
    cfg.num_workers = a.workers
    cfg.lr = a.lr
    cfg.data_root = a.data
    cfg.foveation = not a.no_foveation
    cfg.log_polar = a.logpolar
    # Keep CNN and LPNet runs in separate folders so checkpoints don't collide.
    cfg.out_dir = a.out or ("outputs_lpnet" if a.logpolar else "outputs")
    cfg.seed = a.seed

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = (not a.no_amp) and device == "cuda"   # mixed precision only helps on CUDA
    scaler = torch.amp.GradScaler(device, enabled=amp)
    os.makedirs(cfg.out_dir, exist_ok=True)
    csv_path = os.path.join(cfg.out_dir, "metrics.csv")
    print(f"device={device}  stages={cfg.stages}  epochs/stage={cfg.epochs}  "
          f"batch={cfg.batch_size}  workers={cfg.num_workers}  amp={amp}  "
          f"foveation={cfg.foveation}  log_polar={cfg.log_polar}  "
          f"model={'LPNet' if cfg.log_polar else 'CNN'}  out={cfg.out_dir}")

    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["global_epoch", "stage_classes", "stage_epoch",
             "train_acc", "upright_acc", "inverted_acc", "train_loss"])

    model = None
    criterion = nn.CrossEntropyLoss()
    global_epoch = 0

    for n_classes in cfg.stages:
        classes, train_loader, up_loader, inv_loader = build_loaders(cfg, n_classes)
        if model is None:
            model = build_resnet50(n_classes, pretrained=a.pretrained)
        else:
            model = expand_classifier(model, n_classes)   # carry weights forward
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

        print(f"\n=== Stage: {n_classes} classes  |  "
              f"train={len(train_loader.dataset)} imgs x {cfg.num_crops} crops, "
              f"val={len(up_loader.dataset)} imgs (held out) ===")
        for e in range(cfg.epochs):
            tr_acc, tr_loss = train_one_epoch(model, train_loader, optimizer,
                                              criterion, device, scaler, amp)
            up = evaluate(model, up_loader, device)
            inv = evaluate(model, inv_loader, device)
            global_epoch += 1
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow(
                    [global_epoch, n_classes, e + 1,
                     f"{tr_acc:.4f}", f"{up:.4f}", f"{inv:.4f}", f"{tr_loss:.4f}"])
            print(f"  epoch {e + 1:2d}/{cfg.epochs}  "
                  f"train={tr_acc:.3f}  upright={up:.3f}  inverted={inv:.3f}  "
                  f"acc_lost={accuracy_lost(up, inv):.3f}")

        ckpt = os.path.join(cfg.out_dir, f"ckpt_stage{n_classes}.pt")
        torch.save({"state_dict": model.state_dict(),
                    "num_classes": n_classes, "classes": classes}, ckpt)
        print(f"  saved {ckpt}")

    print(f"\nDone. Metrics -> {csv_path}")


if __name__ == "__main__":
    main()
