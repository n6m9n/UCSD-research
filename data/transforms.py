"""Data transformations from the paper (§2.1), adapted to the project spec.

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

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision import transforms
from PIL import Image

from config import Config, IMAGENET_MEAN, IMAGENET_STD
from data.foveat_img import foveat_img


def foveate_paper(pil_img: Image.Image) -> torch.Tensor:
    """Exact SALICON foveation (data/foveat_img.foveat_img) on a PIL RGB image.

    Fixation = image center. Returns a CHW float tensor in [0,1].
    """
    arr = np.asarray(pil_img.convert("RGB"))            # HxWx3 uint8
    h, w = arr.shape[:2]
    fov = foveat_img(arr, [(w / 2.0, h / 2.0)])         # fixation at the center
    return torch.from_numpy(fov.copy()).permute(2, 0, 1).float() / 255.0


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


def log_polar(img: torch.Tensor, out_hw=None, fixation=None,
              r_min: float = 1.0) -> torch.Tensor:
    """Log-polar map of a CHW image about the fixation point (paper §2.1, LPNet).

    Maps Cartesian (x, y) -> (theta, log r). theta runs down the ROWS (vertical axis)
    and log-radius across the COLUMNS, so a rotation of the input becomes a *vertical
    shift* of the output (the property the paper relies on). The angular axis is
    periodic, so a 180deg rotation shifts the image by half its height and the part
    that runs off one edge wraps to the other -- the "rearrangement" that drives the
    inversion effect in LPNet.
    """
    import torch.nn.functional as F

    C, H, W = img.shape
    out_h, out_w = (H, W) if out_hw is None else out_hw
    if fixation is None:
        cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    else:
        cy, cx = fixation
    r_max = math.hypot(max(cx, W - 1 - cx), max(cy, H - 1 - cy))  # to farthest corner

    # theta in [0, 2pi) down the rows (arange, not linspace, to keep clean periodicity)
    theta = (torch.arange(out_h, dtype=torch.float32) / out_h) * (2 * math.pi)
    # log-spaced radius across the columns
    r = torch.exp(torch.linspace(math.log(r_min), math.log(r_max), out_w))

    xs = cx + r.view(1, out_w) * torch.cos(theta).view(out_h, 1)   # (out_h, out_w)
    ys = cy + r.view(1, out_w) * torch.sin(theta).view(out_h, 1)
    gx = xs / (W - 1) * 2 - 1                                       # -> grid_sample [-1,1]
    gy = ys / (H - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)              # (1, out_h, out_w, 2)
    out = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True)
    return out.squeeze(0)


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
            if self.cfg.foveation and self.cfg.paper_foveation:
                t = foveate_paper(crop)                      # exact SALICON foveat_img
            else:
                t = TF.to_tensor(crop)
                if self.cfg.foveation:
                    t = foveate(t, self.cfg.fov_levels, self.cfg.fov_sigma_step)
            if self.cfg.log_polar:
                t = log_polar(t, r_min=self.cfg.lp_r_min)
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
        if self.cfg.foveation and self.cfg.paper_foveation:
            t = foveate_paper(img)                           # exact SALICON foveat_img
        else:
            t = TF.to_tensor(img)
            if self.cfg.foveation:
                t = foveate(t, self.cfg.fov_levels, self.cfg.fov_sigma_step)
        if self.cfg.log_polar:
            t = log_polar(t, r_min=self.cfg.lp_r_min)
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


def _lp_preview(data_root: str, out_path: str):
    """Grid showing rotation -> vertical shift. Row 1 = foveated image at 0/15/180 deg;
    Row 2 = their log-polar maps (watch the pattern slide vertically)."""
    import os
    from torchvision.utils import make_grid, save_image

    cfg = Config()
    classes = sorted(d for d in os.listdir(data_root)
                     if os.path.isdir(os.path.join(data_root, d)))
    cdir = os.path.join(data_root, classes[0])
    files = [f for f in sorted(os.listdir(cdir))
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    img = Image.open(os.path.join(cdir, files[0])).convert("RGB")
    s = int(cfg.img_size * 256 / 224)
    base = TF.center_crop(TF.resize(img, s), [cfg.img_size, cfg.img_size])

    cart, lp = [], []
    for ang in (0, 15, 180):
        rot = base.rotate(ang, resample=Image.BILINEAR, expand=False)
        t = foveate(TF.to_tensor(rot), cfg.fov_levels, cfg.fov_sigma_step)
        cart.append(t.clamp(0, 1))
        lp.append(log_polar(t, r_min=cfg.lp_r_min).clamp(0, 1))
    grid = make_grid(torch.stack(cart + lp, dim=0), nrow=3)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    save_image(grid, out_path)
    print(f"Wrote log-polar preview (cols=0/15/180deg, row1=foveated, row2=log-polar) "
          f"-> {out_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Augmentation / log-polar preview grids")
    p.add_argument("--preview", help="data root for the 4-crop augmentation grid")
    p.add_argument("--lp-preview", help="data root for the log-polar (rotation) grid")
    p.add_argument("--out", default="outputs/aug_preview.png")
    a = p.parse_args()
    if a.lp_preview:
        _lp_preview(a.lp_preview, a.out)
    elif a.preview:
        _preview(a.preview, a.out)
    else:
        p.error("pass --preview or --lp-preview")
