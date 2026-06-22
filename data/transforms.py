"""Data transformations from the paper (§2.1), adapted to the mentor's instructions.

  * FourCropRotate : 4 random crops (~65% area, no padding), each with its own
                     random rotation in [-rot, +rot], then foveated.   (training)
  * EvalTransform  : deterministic center view, optionally rotated 180 (inverted),
                     then foveated.                                      (validation)
  * foveate        : SALICON / Jiang-et-al.-2015 style retinal foveation -- sharp at
                     the fixation point (crop center), blur grows with eccentricity.

Run as a script to dump an augmentation preview grid:
    python -m data.transforms --preview data/raw --out outputs/aug_preview.png
"""
import math
import random

import torch
import torchvision.transforms.functional as TF
from torchvision import transforms
from PIL import Image

from config import Config, IMAGENET_MEAN, IMAGENET_STD


# --------------------------------------------------------------------------- #
# Foveation (SALICON-style multi-resolution blur pyramid blended by eccentricity)
# --------------------------------------------------------------------------- #
def foveate(img: torch.Tensor, num_levels: int = 6, sigma_step: float = 1.2,
            fixation=None) -> torch.Tensor:
    """Foveate a CHW image in [0,1].

    Builds ``num_levels`` increasingly-blurred copies (a Gaussian blur pyramid),
    then for every pixel blends between the two pyramid levels selected by that
    pixel's eccentricity (distance from the fixation point, normalized to the
    farthest corner). Center (eccentricity 0) -> level 0 (sharp); the image edge
    -> the most-blurred level. This mimics high-resolution foveal vision falling
    off to low-resolution peripheral vision (paper §2.1; Jiang et al., 2015).
    """
    C, H, W = img.shape
    if fixation is None:
        fy, fx = (H - 1) / 2.0, (W - 1) / 2.0
    else:
        fy, fx = fixation

    # Blur pyramid: level 0 is the original, level k uses sigma = sigma_step * k.
    levels = [img]
    for k in range(1, num_levels):
        sigma = sigma_step * k
        ksize = int(2 * round(3 * sigma) + 1)  # odd kernel covering +/-3 sigma
        levels.append(TF.gaussian_blur(img, kernel_size=[ksize, ksize],
                                       sigma=[sigma, sigma]))
    levels = torch.stack(levels, dim=0)  # (L, C, H, W)

    # Eccentricity map normalized so the farthest corner == 1.0.
    ys = torch.arange(H, dtype=torch.float32).view(H, 1)
    xs = torch.arange(W, dtype=torch.float32).view(1, W)
    dist = torch.sqrt((ys - fy) ** 2 + (xs - fx) ** 2)  # (H, W)
    max_d = max(math.hypot(cy - fy, cx - fx)
                for cy in (0, H - 1) for cx in (0, W - 1))
    ecc = (dist / max_d).clamp(0, 1)
    level_pos = ecc * (num_levels - 1)  # continuous target level per pixel (H,W)

    # Triangular (linear) interpolation weights between adjacent pyramid levels.
    idx = torch.arange(num_levels, dtype=torch.float32).view(num_levels, 1, 1)
    w = (1.0 - (idx - level_pos.unsqueeze(0)).abs()).clamp(min=0)  # (L, H, W)
    w = w / w.sum(dim=0, keepdim=True)
    out = (levels * w.unsqueeze(1)).sum(dim=0)  # (C, H, W)
    return out


def _random_crop_box(W: int, H: int, frac: float):
    """Top-left + size of a crop with ~`frac` of the pixels, fully inside the image."""
    scale = math.sqrt(frac)                       # area frac -> side scale
    cw = max(1, min(W, round(W * scale)))
    ch = max(1, min(H, round(H * scale)))
    left = random.randint(0, W - cw)
    top = random.randint(0, H - ch)
    return left, top, cw, ch


# --------------------------------------------------------------------------- #
# Training transform: 4 crops -> per-crop rotation -> foveation
# --------------------------------------------------------------------------- #
class FourCropRotate:
    """PIL image -> tensor of shape (num_crops, C, img_size, img_size)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        W, H = img.size
        crops = []
        for _ in range(self.cfg.num_crops):
            left, top, cw, ch = _random_crop_box(W, H, self.cfg.crop_fraction)
            crop = img.crop((left, top, left + cw, top + ch))  # no padding
            angle = random.uniform(-self.cfg.rot_range_deg, self.cfg.rot_range_deg)
            crop = crop.rotate(angle, resample=Image.BILINEAR, expand=False)
            crop = crop.resize((self.cfg.img_size, self.cfg.img_size), Image.BILINEAR)
            t = TF.to_tensor(crop)
            if self.cfg.foveation:
                t = foveate(t, self.cfg.fov_levels, self.cfg.fov_sigma_step)
            crops.append(self.normalize(t))
        return torch.stack(crops, dim=0)


# --------------------------------------------------------------------------- #
# Eval transform: deterministic center view, optional 180 inversion, foveation
# --------------------------------------------------------------------------- #
class EvalTransform:
    """PIL image -> tensor (C, img_size, img_size). No random crop/rotation."""

    def __init__(self, cfg: Config, inverted: bool = False):
        self.cfg = cfg
        self.inverted = inverted
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        if self.inverted:
            # 180 is exact -> no border padding introduced.
            img = img.rotate(self.cfg.inverted_angle, expand=False)
        resize_to = int(self.cfg.img_size * 256 / 224)
        img = TF.resize(img, resize_to)                      # shorter side
        img = TF.center_crop(img, [self.cfg.img_size, self.cfg.img_size])
        t = TF.to_tensor(img)
        if self.cfg.foveation:
            t = foveate(t, self.cfg.fov_levels, self.cfg.fov_sigma_step)
        return self.normalize(t)


# --------------------------------------------------------------------------- #
# Preview utility
# --------------------------------------------------------------------------- #
def _preview(data_root: str, out_path: str):
    """Save a grid: each row = one source image -> its 4 foveated, rotated crops."""
    import os
    from torchvision.utils import make_grid, save_image

    cfg = Config()
    inv_mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    inv_std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    fcr = FourCropRotate(cfg)

    classes = sorted(d for d in os.listdir(data_root)
                     if os.path.isdir(os.path.join(data_root, d)))
    tiles = []
    for c in classes[:4]:
        cdir = os.path.join(data_root, c)
        files = [f for f in sorted(os.listdir(cdir))
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not files:
            continue
        img = Image.open(os.path.join(cdir, files[0]))
        crops = fcr(img)                       # (4, C, H, W) normalized
        crops = crops * inv_std + inv_mean     # de-normalize for viewing
        tiles.append(crops.clamp(0, 1))
    grid = make_grid(torch.cat(tiles, dim=0), nrow=cfg.num_crops)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    save_image(grid, out_path)
    print(f"Wrote preview grid -> {out_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Augmentation preview grid")
    p.add_argument("--preview", required=True, help="data root (data/raw)")
    p.add_argument("--out", default="outputs/aug_preview.png")
    a = p.parse_args()
    _preview(a.preview, a.out)
