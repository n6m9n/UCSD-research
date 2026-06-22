"""Stage-aware dataset + dataloaders reading the visible on-disk train/val split.

Expects the split folders produced by data/split_dataset.py:
    data/train/00_Golden_Retriever/img_xxx.jpg   (training images)
    data/val/00_Golden_Retriever/img_xxx.jpg     (held-out validation images)

The numeric breed prefix fixes the ordering so Stage-1 (4 classes) is the first 4
folders, Stage-2 (8) the first 8, etc. -- the nested progression the paper relies on.

TRAIN vs VAL are separate folders, so there is no image overlap. Training images get
the 4-crop / rotation / foveation augmentation (`FourCropRotate`); the held-out val
images are shown upright (0deg) and inverted (180deg) (`EvalTransform`).
"""
import os

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from config import Config
from data.transforms import FourCropRotate, EvalTransform

_IMG_EXT = (".jpg", ".jpeg", ".png")


def list_classes(root: str):
    """Class folders sorted by numeric prefix (fixed progression order)."""
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)) and d[:2].isdigit())


def _samples(root: str, classes):
    """List of (path, label) for the given classes under `root`."""
    class_to_idx = {c: i for i, c in enumerate(classes)}
    samples = []
    for c in classes:
        cdir = os.path.join(root, c)
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith(_IMG_EXT):
                samples.append((os.path.join(cdir, f), class_to_idx[c]))
    return samples


class ImageListDataset(Dataset):
    """Wraps an explicit list of (path, label) samples + a transform."""

    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.transform(Image.open(path)), label


def build_loaders(cfg: Config, n_classes: int):
    """(classes, train_loader, upright_loader, inverted_loader) for a stage.

    Reads training images from cfg.train_root and the held-out validation images from
    cfg.val_root. Upright and inverted loaders use the SAME val images (only the
    rotation differs).
    """
    if not os.path.isdir(cfg.train_root) or not os.path.isdir(cfg.val_root):
        raise FileNotFoundError(
            f"Missing split folders ({cfg.train_root} / {cfg.val_root}). "
            f"Run:  python data/split_dataset.py")

    classes = list_classes(cfg.train_root)[:n_classes]
    if len(classes) < n_classes:
        raise ValueError(
            f"Need {n_classes} class folders in {cfg.train_root} but found "
            f"{len(classes)}. Download more breeds + re-run split_dataset.py.")

    train_s = _samples(cfg.train_root, classes)
    val_s = _samples(cfg.val_root, classes)

    train_ds = ImageListDataset(train_s, FourCropRotate(cfg))
    up_ds = ImageListDataset(val_s, EvalTransform(cfg, inverted=False))
    inv_ds = ImageListDataset(val_s, EvalTransform(cfg, inverted=True))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, drop_last=False)
    up_loader = DataLoader(up_ds, batch_size=cfg.batch_size, shuffle=False,
                           num_workers=cfg.num_workers)
    inv_loader = DataLoader(inv_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers)
    return classes, train_loader, up_loader, inv_loader
