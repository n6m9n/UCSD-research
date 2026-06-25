# Visual Expertise Inversion-Effect CNN (POC)

A from-scratch reimplementation of the **standard-CNN** pipeline from
*"Visual Expertise Explains Image Inversion Effects"* (Gahl et al., UniReps 2023),
adapted to instructions: **ResNet50**, progressive expertise training
(**4 → 8 → 16** classes, **40 epochs each**), augmentation = **4 random crops +
per-crop random rotation (±10°) + foveation**. Optional **log-polar** transform turns
the model into **LPNet** (`--logpolar`). No YOLO/salience cropping.

The goal of this repo is to **prove the pipeline runs end-to-end on ~100 ImageNet dog
images**, and to produce the two paper-style accuracy graphs.

> **Branch `paper-faithful`:** this branch matches the original LPnet repo
> (`gitlab.nrp-nautilus.io/marthagahl/lpnet`) on three points:
> (1) **exact SALICON foveation** — `data/foveat_img.py`, ported verbatim (`cfg.paper_foveation`);
> (2) **their pooling head** — `AvgPool2d(kernel_size=6, stride=1)`, which requires a
> **192px input** (`img_size=192` → 6×6 feature map); (3) **their 2-FC classifier head**
> — `fc1: 2048→1000`, `fc2: 1000→C`, with `fc2` rows **copied** on each stage expansion.
> Optimizer/data/log-polar are unchanged from `main`.

> **Status:**



## 1. The idea in one minute

Humans recognize **upright** faces/objects-of-expertise much better than **inverted**
ones — the *inversion effect*. The paper shows a CNN reproduces this: as it learns to
tell apart **more** subordinate categories (more "expertise"), the gap between its
upright-test accuracy and inverted-test accuracy **grows**.

We mimic "increasing expertise" by **progressively training on more classes**
(4, then 8, then 16), carrying weights forward each time, and after every epoch we
measure three things:

- **train accuracy**
- **upright validation accuracy** (test images at 0°)
- **inverted validation accuracy** (test images at 180°)

The headline metric is **percent accuracy lost to inversion**:

```
Acc_lost = (Acc_upright − Acc_inverted) / Acc_upright
```

---

## 2. Directory structure

```
Research UCSD/
├── CLAUDE.md                     # Project plan, spec, progress tracker (read first)
├── README.md                     # This file
├── requirements.txt              # Python deps
├── config.py                     # Default hyperparams + argparse helpers
├── 15_Visual_Expertise_Explains_I.pdf
├── paper.txt                     # Extracted paper text (reference)
│
├── data/
│   ├── download_imagenet_subset.py   # Pull N dog breeds × K images into data/raw/
│   ├── split_dataset.py              # Copy data/raw -> visible data/train + data/val
│   ├── transforms.py                 # FourCropRotate, Foveation, eval transforms
│   └── dataset.py                    # Stage-aware loaders reading train/ and val/
│
├── model.py                      # build_resnet50(), expand_classifier()
├── metrics.py                    # accuracy(), accuracy_lost()
├── train.py                      # Progressive training loop (4→8→16, 40 epochs each)
├── eval.py                       # Upright vs inverted evaluation of a checkpoint
├── plot.py                       # Graph 1 (Fig 3 style) + Graph 2 (Fig 4 style)
│
├── data/raw/                     # Download pool: all <breed>/<img>.jpg  (gitignored)
├── data/train/                   # Materialized training split: <breed>/<img>.jpg
├── data/val/                     # Materialized held-out val split: <breed>/<img>.jpg
├── data/split.json               # Per-breed train/val counts (summary)
└── outputs/                      # Run artifacts (gitignored)
    ├── aug_preview.png           # Sanity grid of augmented crops
    ├── metrics.csv               # epoch, stage, train_acc, upright_acc, inverted_acc
    ├── ckpt_stage{4,8,16}.pt     # Per-stage checkpoints
    ├── graph1_accuracy.png       # train/upright/inverted vs epoch
    ├── graph2_accuracy_lost.png  # Acc_lost vs number of classes
    └── graph3_accuracy_lost_vs_epoch.png  # Acc_lost vs epoch
```

---

## 3. Module-by-module spec

### `config.py`
Central defaults, all overridable by CLI flag:

| Param | Default | Notes |
|-------|---------|-------|
| `stages` | `[4, 8, 16]` | Class count per phase (paper: 4,8,16,32,64,128). |
| `epochs_per_stage` | `40` | Paper value. |
| `batch_size` | `48` | Paper value. |
| `optimizer` | `adam` | Paper uses Adam. |
| `lr` | `1e-3` | Adam default (paper unspecified). |
| `crop_fraction` | `0.65` | Fraction of **pixels** per crop → side ≈ √0.65 ≈ 0.806. |
| `num_crops` | `4` | Crops per image. |
| `rot_range_deg` | `10.0` | Train rotation ∈ [−10, +10] . Paper=15. |
| `inverted_angle` | `180` | Inverted test condition. |
| `img_size` | `224` | ResNet50 input. |
| `images_per_class` | `25` | POC; lower for the 100-image smoke test. |
| `val_fraction` | `0.2` | Per-breed held-out validation split (5 of 25). |
| `foveation` | `True` | Toggle. |
| `log_polar` | `False` | `--logpolar` turns it on → **LPNet** (rotation→vertical shift). |
| `lp_r_min` | `1.0` | Smallest sampled radius (px) from the fixation in the log-polar map. |

### `data/download_imagenet_subset.py`
- Downloads / copies **N dog-breed synsets** × **K images** into `data/raw/<breed>/`.
- Sources (decide via `CLAUDE.md` Q5): a local ImageNet path, or HuggingFace/`timm`
  ImageNet dog synsets. Provides a deterministic class ordering so stages are
  reproducible (stage-1 classes ⊂ stage-2 classes ⊂ …).
- CLI: `--num-classes`, `--images-per-class`, `--out data/raw`.

### `data/transforms.py`
Implements the paper §2.1 transforms as composable callables.

- **`FourCropRotate(crop_fraction=0.65, n_crops=4, rot_range=10)`**
  Returns a **list of 4** tensors. For each: pick a random top-left so a
  `0.806·H × 0.806·W` window fits **without padding** (crop stays inside the image),
  then rotate by a fresh `U(−rot_range, +rot_range)` angle, then resize to `img_size`.
- **`Foveation(levels=..., sigma_schedule=...)`**
  Jiang et al. (2015)-style retinal foveation: build a blur pyramid and blend by
  eccentricity so the **center stays sharp** and blur **grows radially**. Documented
  kernel/eccentricity schedule lives in the docstring; POC uses a faithful
  approximation (see `CLAUDE.md` Q3).
- **`log_polar(img, ...)`** *(optional, enabled by `--logpolar`)*
  Cartesian → (θ, log r) map about the fixation, θ on the **vertical** axis so a
  rotation becomes a **vertical shift** (periodic, so 180° wraps). Implemented with
  `grid_sample` (no extra dependency). Applied **after** foveation. This is what makes
  the model **LPNet** instead of the foveated CNN.
- **`UprightEval` / `InvertedEval`**
  Deterministic: center-crop → (180° rotate for inverted) → foveate → (log-polar) →
  resize. **No** random crop, **no** random rotation. Val images get the *same*
  log-polar transform as training when `--logpolar` is set.
- Standard ImageNet normalization (`mean/std`) applied last in every path.

### `data/split_dataset.py`
- **Materializes a visible train/val split.** Reads the pool in `data/raw/<breed>/` and
  **copies** each breed's images into `data/train/<breed>/` and `data/val/<breed>/` so
  both sets are real, browsable folders (not an in-memory split).
- Deterministic per-class seeded shuffle → re-running gives the same partition. With 25
  imgs/breed and `val_fraction=0.2` → **20 train / 5 val** per breed. Writes a count
  summary to `data/split.json`. Run once after downloading: `python data/split_dataset.py`.

### `data/dataset.py`
- **No leakage:** train and val are separate folders (`cfg.train_root`, `cfg.val_root`).
- **`ImageListDataset(samples, transform)`** wraps an explicit `(path, label)` list.
  - Train dataset uses `FourCropRotate` → each image yields **4 augmented crops**.
  - Upright/inverted datasets use the **same held-out val images** with `EvalTransform`.
- **`build_loaders(cfg, n_classes)`** → `(classes, train_loader, upright_loader,
  inverted_loader)`. Reads training images from `data/train/` and val from `data/val/`;
  labels follow the fixed breed ordering, stable as stages grow.

### `model.py`
- **`build_resnet50(num_classes, pretrained=False)`** → `torchvision.models.resnet50`
  with `fc` replaced by `Linear(2048, num_classes)`.
- **`expand_classifier(model, new_num_classes)`** → swap in a larger `fc`,
  **copying the existing rows** for already-seen classes and randomly initializing the
  new ones, so the backbone + old class weights carry over between stages (paper:
  "each phase is pretraining for the next").

### `metrics.py`
- `accuracy(logits, targets)` → top-1.
- `accuracy_lost(acc_up, acc_inv)` → `(acc_up − acc_inv) / acc_up`, guarded for
  `acc_up == 0`.

### `train.py`
The progressive expertise loop (paper §3.1):

```
model = build_resnet50(stages[0])
for i, n_classes in enumerate(stages):              # 4, 8, 16
    if i > 0:
        model = expand_classifier(model, n_classes) # carry weights forward
    train_loader, up_loader, inv_loader = loaders_for_stage(n_classes)
    opt = Adam(model.parameters(), lr)
    for epoch in range(40):
        train_acc = train_one_epoch(model, train_loader, opt)
        up_acc    = evaluate(model, up_loader)       # 0°
        inv_acc   = evaluate(model, inv_loader)      # 180°
        log_csv(stage=n_classes, epoch, train_acc, up_acc, inv_acc)
    save_checkpoint(model, f"outputs/ckpt_stage{n_classes}.pt")
```

- Writes one row per epoch to `outputs/metrics.csv`.
- CLI: `--stages 4 8 16 --epochs 40 --batch-size 48 --lr 1e-3 --data data/raw`.
- `--smoke` flag → tiny epochs/images for the run-through test.

### `eval.py`
- Loads a checkpoint, runs upright + inverted loaders, prints `Acc_up`, `Acc_inv`,
  `Acc_lost`. CLI: `--ckpt outputs/ckpt_stage16.pt --data data/raw`.

### `plot.py`
- **Graph 1 (`graph1_accuracy.png`)** — paper Figure 3 style. X = epoch (continuous
  across stages, with stage boundaries marked). Three curves:
  **green = train**, **orange = upright val**, **magenta = inverted val**.
- **Graph 2 (`graph2_accuracy_lost.png`)** — paper Figure 4 style. X = number of
  classes (4, 8, 16), Y = `Acc_lost` at the end of each stage.
- **Graph 3 (`graph3_accuracy_lost_vs_epoch.png`)** — `Acc_lost` at *every* epoch
  (continuous across stages, boundaries marked). Shows the inversion effect building
  during training and dipping at each stage boundary.
- Reads only `outputs/metrics.csv`, so it can be re-run without retraining.

---

## 4. How to run

```bash
# 0. install
pip install -r requirements.txt

# 1. get the ImageNet dog subset (16 breeds x 25 images = 400) -> data/raw/
python data/download_imagenet_subset.py --num-classes 16 --images-per-class 25 --out data/raw

# 1b. make the visible train/val split -> data/train/ + data/val/ (20/5 per breed)
python data/split_dataset.py

# 2. quick sanity: dump an augmentation preview grid
python -m data.transforms --preview data/train --out outputs/aug_preview.png

# 3. smoke train (few epochs to prove it runs)
python train.py --stages 4 8 16 --smoke --data data/raw

# 4. full POC train (40 epochs/stage)
python train.py --stages 4 8 16 --epochs 40                 # foveated CNN  -> outputs/

# 4b. LPNet variant (adds the log-polar transform); separate weights + output dir
python -m data.transforms --lp-preview data/train --out outputs/lp_preview.png  # see it first
python train.py --stages 4 8 16 --epochs 40 --logpolar      # LPNet -> outputs_lpnet/

# 5. evaluate a stage checkpoint
python eval.py --ckpt outputs/ckpt_stage16.pt --data data/raw

# 6. make the graphs
python plot.py --metrics outputs/metrics.csv --out outputs/
```

---

## 5. What "correct" looks like (POC acceptance)

- `train.py` runs all three stages without crashing; classifier head grows 4→8→16 and
  backbone weights persist across stages.
- `metrics.csv` has per-epoch `train_acc`, `upright_acc`, `inverted_acc`.
- A **visible accuracy dip at each stage boundary** (new classes added) — expected.
- Both graphs render. Graph 1 shows three curves; Graph 2 shows `Acc_lost` per stage.
- On ~100 images numbers will be noisy / near chance — **that is fine**; this validates
  the *code*, not the science. Real numbers come once we have the GPU cluster + full
  dog dataset.

---

## 6. Deviations from the paper (intentional)
See the table in `CLAUDE.md §2`. Summary: train rotation ±10° (not ±15°), **foveation
on but log-polar off** (standard CNN, not LPNet), no YOLO/salience cropping, stages
capped at 16 for the POC.

---

## 7. References
- Gahl, Kulkarni, Pathak, Russell, Cottrell. *Visual Expertise Explains Image Inversion
  Effects.* UniReps 2023. OpenReview `KWYQu2TxhE`. (Local: `15_Visual_Expertise_Explains_I.pdf`, `paper.txt`.)
- He et al., 2016 — ResNet-50.
- Jiang et al., 2015 — foveation algorithm.
