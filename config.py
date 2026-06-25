"""Central configuration for the Visual-Expertise inversion-effect POC.

All values here are defaults; train.py / eval.py expose the important ones as CLI
flags. See CLAUDE.md for the spec and reconciliation notes.
"""
from dataclasses import dataclass, field
from typing import List, Tuple

# Standard ImageNet normalization (ResNet50 was designed around these stats).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Fixed breed ordering for the progressive stages.  The four lead example
# breeds come first so Stage-1 (4 classes) == {Golden, Labrador, GSD, Beagle}.
# These names match the ClassLabel names in the `amaye15/stanford-dogs` dataset.
DEFAULT_BREEDS: List[str] = [
    "Golden Retriever",      # stage 1 (4 classes)
    "Labrador Retriever",
    "German Shepherd",
    "Beagle",
    "Boxer",                 # stage 2 (8 classes)
    "Rottweiler",
    "Doberman",
    "Pug",
    "Chihuahua",             # stage 3 (16 classes)
    "Pomeranian",
    "Border Collie",
    "Siberian Husky",
    "Great Dane",
    "Newfoundland",
    "Bloodhound",
    "Whippet",
]


@dataclass
class Config:
    # --- progressive expertise schedule (paper §3.1) ---
    stages: Tuple[int, ...] = (4, 8, 16)   # classes per phase
    epochs: int = 40                       # epochs per stage (paper value)

    # --- optimization (paper §3.1) ---
    batch_size: int = 48                   # paper value
    lr: float = 1e-3                       # Adam default (paper unspecified)

    # --- data transforms (paper §2.1) ---
    num_crops: int = 4                     # 4 random crops per image
    crop_fraction: float = 0.65            # ~65% of pixels per crop (no padding)
    rot_range_deg: float = 10.0            # train rotation [-10, +10] (project default; paper=15)
    inverted_angle: int = 180             # inverted test condition
    img_size: int = 192                    # 192/32 = 6x6 feature map -> AvgPool2d(6,1)

    # --- foveation (paper §2.1, SALICON / Jiang et al. 2015 style) ---
    foveation: bool = True
    paper_foveation: bool = True           # True = exact foveat_img (data/foveat_img.py)
    fov_levels: int = 6                    # blur-pyramid levels (approx path only)
    fov_sigma_step: float = 1.2            # gaussian sigma grows sigma_step * level (approx)

    # --- log-polar transform (paper §2.1; defines LPNet when on) ---
    log_polar: bool = False                # OFF = foveated CNN; ON = LPNet
    lp_r_min: float = 1.0                  # smallest sampled radius (pixels) from fixation

    # --- data / io ---
    data_root: str = "data/raw"            # full download pool (all images/breed)
    train_root: str = "data/train"         # materialized training split (visible)
    val_root: str = "data/val"             # materialized held-out val split (visible)
    out_dir: str = "outputs"
    images_per_class: int = 25
    val_fraction: float = 0.2              # per-class held-out validation split (5/25)
    num_workers: int = 0                   # 0 is safest on Windows
    seed: int = 0
