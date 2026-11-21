"""Builds phase3/F26-8.ipynb (Phase 3: Implementation & Execution). Run: python build_notebook.py"""
import json
from pathlib import Path

cells = []


def _lines(s):
    s = s.strip("\n")
    parts = s.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(s)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(s)})


# ======================================================================= 0. Title
md(r"""
# F26-8 · Phase 3: Implementation & Execution

**AI2002 Artificial Intelligence, Fall 2026 · Group 8 (BSE-5A) · Track B: Research & Development**

**Research question:** does sharing one ResNet50 between skin-lesion and vehicle images (hard parameter sharing, Lee et al. 2018) improve, keep or reduce each domain's performance, compared with two independent ResNet50s?

| Experiment | Model | Trained on |
| --- | --- | --- |
| **A** (baseline) | two independent ImageNet-pretrained ResNet50s | skin only / vehicles only |
| **B** (shared) | one shared ResNet50 trunk, with its own input stem and classification head per domain | both domains together |

**How to run on Kaggle**
1. **Add Input:** `kmader/skin-cancer-mnist-ham10000`, `iamsandeepprasad/vehicle-data-set`, and our Phase 2 outputs (`F26-8_outputs.zip`, uploaded as a private dataset).
2. **Settings:** Accelerator **GPU T4 x2**, Internet **On** (needed to download the ImageNet weights).
3. **Dry run:** set `QUICK = True` in Section 1 and Run All (about 5 minutes). Check that the resume test passes and read the projected time.
4. **Real run:** set `QUICK = False`, then **Save Version → Save & Run All** (about 1 hour, runs in the background).

The **test split is never loaded** in this notebook: it stays untouched for one final evaluation in Phase 4.
Every code cell has a short note above it: **What** it does, **Why** we need it, and the **Concept** behind it.
""")

# ======================================================================= 1. Setup
md(r"""
## 1. Setup

**What:** libraries, every setting in one place, finding the three inputs, and downloading the ImageNet weights.
**Why:** one settings block guarantees that Experiments A and B use identical settings. Finding the inputs by name survives Kaggle changing its folder layout (it did in Phase 2).
**Concept, training as a search:** training looks for weights that make few mistakes. Each step moves the weights a little "downhill" on the error, like hill climbing in reverse. The **learning rate** is the step size: the layers that already learned from ImageNet get small steps (we don't want to destroy what they know), while the brand-new classification heads get bigger steps (they start from random numbers).
""")
code(r"""
import os, sys, copy, json, math, time, random, shutil, zipfile, warnings
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import v2 as T
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

warnings.filterwarnings("ignore", category=UserWarning)   # hide harmless library notices (real errors still show)

# ---- The one switch you change ----------------------------------------------------------------------
QUICK = False      # True = 5-minute dry run on a few batches (checks that everything works); False = the real run

# ---- Settings used everywhere: change them here and nowhere else ------------------------------------
# (The os.environ lines only exist so we could test this notebook on fake data on a laptop; on Kaggle the defaults apply.)
if os.environ.get("QUICK") == "1":
    QUICK = True
SEED = 42                     # fixes every random step, so every run makes the same choices
FULL_EPOCHS = 12              # the real run: 12 passes over the training data, for A and for B
EPOCHS = int(os.environ.get("EPOCHS", 2 if QUICK else FULL_EPOCHS))
BATCH_VEHICLE = int(os.environ.get("BATCH_VEHICLE", 64))   # vehicle images per training step (Section 2b sizes the skin batch)
QUICK_STEPS = int(os.environ.get("QUICK_STEPS", 10))       # training steps per epoch in the dry run
LR_PRETRAINED = 1e-4          # step size for the stems and trunk, which already learned from ImageNet
LR_HEAD = 1e-3                # step size for the new classification heads, which start from random numbers
WEIGHT_DECAY = 0.01           # gently pulls weights towards zero (AdamW's default): a standard guard against overfitting
WARMUP_EPOCHS = 1             # the learning rate ramps up during epoch 1, then falls along a cosine curve (Section 7)
CACHE_SIDE = 256              # images are kept with their shorter side at 256 px, the same as Phase 2's Resize(256)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"      # False only in the laptop test (skips the weights download)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"    # mixed precision: most maths in 16-bit numbers on the GPU, about twice as fast
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 2 if DEVICE.type == "cuda" else 0))   # background processes preparing batches

# ---- Where the data is, and where results go ---------------------------------------------------------
INPUT_ROOT = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))
OUT = Path(os.environ.get("OUTPUT_ROOT", "/kaggle/working"))
if QUICK:
    OUT = OUT / "quick"                      # dry-run files never mix with the real results
CKPT = OUT / "checkpoints"
for folder in [CKPT, OUT / "figures", OUT / "tables"]:
    folder.mkdir(parents=True, exist_ok=True)


def find_first(name, want_folder=False):
    # Search every input folder for this file (or folder) name, exactly as in Phase 2:
    # Kaggle's mount paths can change, so we never hard-code them.
    for path in sorted(INPUT_ROOT.rglob(name)):
        if path.is_dir() == want_folder:
            return path
    raise FileNotFoundError(f"Could not find '{name}'. Did you add all three inputs?")


HAM_ROOT = find_first("HAM10000_metadata.csv").parent     # the skin dataset
VEH_ROOT = find_first("cardataset", want_folder=True)     # the vehicle dataset
SPLITS = find_first("label_maps.json").parent             # our Phase 2 outputs: split tables, label maps, class weights

if sys.platform.startswith("linux"):
    mp.set_start_method("fork", force=True)    # background workers share the image cache instead of copying it
torch.backends.cudnn.benchmark = True          # let the GPU pick its fastest convolution method for our image sizes
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})

if PRETRAINED:   # download the ImageNet weights now, so a missing Internet connection fails here and not later
    ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=False)

# If an earlier real run was stopped, attach its output as an input: its checkpoints are copied in and training resumes.
if not QUICK:
    for old in sorted(INPUT_ROOT.rglob("*.pt")):
        if old.parent.name == "checkpoints" and "quick" not in old.parts and not (CKPT / old.name).exists():
            shutil.copy(old, CKPT / old.name)
            print("restored checkpoint:", old.name)

print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "no GPU (fine for the laptop test only)")
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| CUDA", torch.version.cuda)
print("skin data   :", HAM_ROOT)
print("vehicle data:", VEH_ROOT)
print("Phase 2 data:", SPLITS)
if QUICK:
    print("\n*** QUICK DRY RUN: a few batches only. Set QUICK = False for the real run. ***")
NUMBERS = {}      # every number the report quotes is collected here; Section 14 turns it into numbers_phase3.tex
""")

# ======================================================================= 2. Load the Phase 2 splits
md(r"""
## 2. Load the Phase 2 splits (train and validation only)

**What:** read the Phase 2 train and validation tables, rebuild each image's file path, and re-check them.
**Why:** both experiments must use exactly the Phase 2 split. Making a new split here would break the promise in our Phase 2 report and make the comparison meaningless.
**Concept, validation vs test:** after every epoch we score the **validation** set to pick the best epoch. Because our choices depend on it, its score is slightly optimistic. The **test** set must never influence a choice, so this notebook does not even open the test files: they are kept for one final, honest exam in Phase 4.
""")
code(r"""
label_maps = json.loads((SPLITS / "label_maps.json").read_text())
class_weights = json.loads((SPLITS / "class_weights.json").read_text())
DOMAINS = ["skin", "vehicle"]
CSV_NAME = {"skin": "ham10000", "vehicle": "vehicle"}
GROUP_COLUMN = {"skin": "lesion_id", "vehicle": "group_id"}
CLASS_NAMES = {d: sorted(label_maps[d], key=label_maps[d].get) for d in DOMAINS}   # in label-number order: 0, 1, 2, ...
NUM_CLASSES = {d: len(CLASS_NAMES[d]) for d in DOMAINS}

# Phase 2 saved full Kaggle paths, but the mount folders can change between notebooks,
# so we rebuild every path from the image id.
skin_path_of = {}
for path in sorted(HAM_ROOT.rglob("*.jpg")):       # sorted: the uppercase copy comes first, the one Phase 2 kept
    if path.stem not in skin_path_of:
        skin_path_of[path.stem] = str(path)

tables = {}
for domain in DOMAINS:
    for split in ["train", "val"]:                 # the test files are not opened: test is reserved for Phase 4
        df = pd.read_csv(SPLITS / f"{CSV_NAME[domain]}_{split}.csv")
        if domain == "skin":
            df["path"] = df["image_id"].map(skin_path_of)
        else:
            df["path"] = [str(VEH_ROOT / image_id) for image_id in df["image_id"]]   # vehicle ids are paths inside cardataset/
        assert df["path"].notna().all() and all(Path(p).exists() for p in df["path"]), f"{domain} {split}: files missing"
        assert (df["label"].map(label_maps[domain]) == df["label_idx"]).all(), "labels and label numbers disagree"
        tables[(domain, split)] = df
        print(f"{domain:7s} {split:5s}: {len(df):,} images")

# Safety checks: the right Phase 2 files, and no lesion / vehicle group in both train and val
if os.environ.get("SKIP_SIZE_CHECK") != "1":
    expected = {("skin", "train"): 7004, ("skin", "val"): 1542, ("vehicle", "train"): 9751, ("vehicle", "val"): 2088}
    for key, n in expected.items():
        assert len(tables[key]) == n, f"{key}: expected {n:,} images. Did you attach the LATEST Phase 2 outputs?"
for domain in DOMAINS:
    train_groups = set(tables[(domain, "train")][GROUP_COLUMN[domain]])
    val_groups = set(tables[(domain, "val")][GROUP_COLUMN[domain]])
    assert not (train_groups & val_groups), f"{domain}: some groups are in both train and val"
print("no lesion or vehicle group appears in both train and val")

# Phase 2's class weights, as a list in label-number order (the order the loss function expects)
CLASS_WEIGHT = {d: torch.tensor([class_weights[d][c] for c in CLASS_NAMES[d]], dtype=torch.float32) for d in DOMAINS}
for d in DOMAINS:
    print(f"{d} class weights:", {c: round(w, 2) for c, w in zip(CLASS_NAMES[d], CLASS_WEIGHT[d].tolist())})
print("test split: not loaded (reserved for Phase 4)")
""")

md(r"""
### 2b. Paired batches: how many images per training step

**What:** decide how many skin and how many vehicle images go into each training step.
**Why:** Experiment B learns from both domains at once, so each step needs images from both. We want every training image used exactly once per epoch, and both domains to run out at the same moment.
**Concept, paired steps:** 9,751 vehicle images ÷ 64 per step = **152 steps** per epoch. 7,004 skin images ÷ 152 steps = **46** per step. So every step takes 46 skin + 64 vehicle images. Experiment A uses the very same batches: the skin batch goes to the skin model, the vehicle batch to the vehicle model. Same images, same order, same number of updates: the only difference between A and B is the sharing.
""")
code(r"""
full_size = {key: len(df) for key, df in tables.items()}
STEPS = full_size[("vehicle", "train")] // BATCH_VEHICLE                         # 9,751 // 64 = 152 steps per epoch
BATCH = {"skin": full_size[("skin", "train")] // STEPS, "vehicle": BATCH_VEHICLE}  # 7,004 // 152 = 46 skin images per step
print(f"every step: {BATCH['skin']} skin + {BATCH['vehicle']} vehicle images | {STEPS} steps per epoch")
for d in DOMAINS:
    left_out = full_size[(d, "train")] - STEPS * BATCH[d]
    print(f"{d}: {left_out} images left out per epoch (the last incomplete batch; a different random few each epoch)")

if QUICK:   # dry run: keep only a few batches of each domain
    for d in DOMAINS:
        tables[(d, "train")] = tables[(d, "train")].sample(QUICK_STEPS * BATCH[d], random_state=SEED).reset_index(drop=True)
        n_val = min(128, len(tables[(d, "val")]))
        tables[(d, "val")] = tables[(d, "val")].sample(n_val, random_state=SEED).reset_index(drop=True)
    print("QUICK: using", {f"{d} {s}": len(df) for (d, s), df in tables.items()}, "images")
NUMBERS.update(batch_skin=BATCH["skin"], batch_vehicle=BATCH["vehicle"], steps_per_epoch=STEPS)
""")

# ======================================================================= 3. Transforms
md(r"""
## 3. Transforms (unchanged from Phase 2)

**What:** the exact transforms from Phase 2: one evaluation transform shared by both domains, and one training augmentation per domain.
**Why:** Phase 2 designed and justified them; Phase 3 must not quietly change them.
**Concept, augmentation:** random but label-preserving changes (crops, flips, small rotations, colour jitter) applied to **training** images only, so the model learns what does not matter. Validation images always get the same fixed transform, so their scores measure real, unchanged images.
""")
code(r"""
# Evaluation: identical for both domains
eval_tf = T.Compose([
    T.Resize(256),                                   # shorter side -> 256 px, shape kept
    T.CenterCrop(224),                               # central 224x224 square (ResNet50's input size)
    T.ToImage(), T.ToDtype(torch.float32, scale=True),   # picture -> tensor of numbers in 0-1
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),        # (value - mean) / std, the scale the pretrained network expects
])

# Training, skin: a lesion has no "up", and its colour matters
skin_train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),      # random zoom/position, keeping at least 70% of the image
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(20),                            # up to +/-20 degrees
    T.ColorJitter(0.1, 0.1, 0.1, 0.02),              # mild brightness/contrast/saturation, tiny hue change
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Training, vehicle: vehicles stand on the ground, and colour does not decide their type
veh_train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),      # keeping at least 60% of the image
    T.RandomHorizontalFlip(),                        # no vertical flips: upside-down buses do not exist
    T.RandomRotation(10),                            # up to +/-10 degrees
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),              # stronger colour changes are fine here
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
TRAIN_TF = {"skin": skin_train_tf, "vehicle": veh_train_tf}
""")

# ======================================================================= 4. Cache
md(r"""
## 4. Image cache: open every image once

**What:** open every training and validation image once, shrink it so its shorter side is 256 px, and keep it in memory as a grid of 0–255 numbers.
**Why:** some vehicle photos are almost 5,000 px wide. Decoding them again in every epoch of both experiments would leave the GPU waiting for the CPU. The benchmark below measures the difference.
**Concept, caching:** do expensive work once and reuse the result, the same idea as a visited set that saves re-exploring states. The first step of Phase 2's evaluation transform is `Resize(256)` anyway, so for evaluation the cache changes **nothing** (proved below). For training, random crops are now cut from the 256-px version instead of the full-size photo; the model receives 224-px images either way.
""")
code(r"""
def load_rgb(path):
    # The one way we open images (as in Phase 2): apply the camera's rotation flag, then make it 3-channel RGB.
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


shrink = T.Resize(CACHE_SIDE)          # exactly the first step of Phase 2's evaluation transform


def load_small(path):
    # Open one image and keep it shrunk: shorter side 256 px, stored as a height x width x 3 grid of 0-255 numbers
    return np.asarray(shrink(load_rgb(path)))


start = time.time()
cache = {}
with ThreadPoolExecutor(max_workers=4) as pool:      # decode 4 images at the same time
    for key, df in tables.items():
        cache[key] = list(pool.map(load_small, df["path"]))
CACHE_SECONDS = time.time() - start
cache_gb = sum(a.nbytes for arrays in cache.values() for a in arrays) / 1e9
print(f"cached {sum(len(v) for v in cache.values()):,} images in {CACHE_SECONDS / 60:.1f} min, using {cache_gb:.2f} GB of memory")

# Proof that the cache does not change what the model sees at evaluation time
check_paths = tables[("skin", "val")]["path"].tolist()[:10] + tables[("vehicle", "val")]["path"].tolist()[:10]
for path in check_paths:
    assert torch.equal(eval_tf(Image.fromarray(load_small(path))), eval_tf(load_rgb(path)))
print("evaluation inputs are identical with and without the cache")


def images_per_second(get_image, items, n=100):
    # How many vehicle training images one CPU core can prepare per second
    items = items[:n]
    start = time.time()
    for item in items:
        veh_train_tf(get_image(item))
    return len(items) / (time.time() - start)


speed_original = images_per_second(load_rgb, tables[("vehicle", "train")]["path"].tolist())
speed_cached = images_per_second(Image.fromarray, cache[("vehicle", "train")])
print(f"vehicle training images per second on one CPU core: {speed_original:.0f} from the original files, "
      f"{speed_cached:.0f} from the cache")
NUMBERS.update(cache_gb=round(cache_gb, 1), cache_minutes=round(CACHE_SECONDS / 60, 1),
               speed_original=round(speed_original), speed_cached=round(speed_cached))
""")

# ======================================================================= 5. Datasets and loaders
md(r"""
## 5. Datasets and loaders

**What:** a `Dataset` that turns one cached image into a model-ready tensor, and `DataLoader`s that serve shuffled batches.
**Why:** a DataLoader prepares the next batches in background processes while the GPU is busy training.
**Concept, reproducible randomness:** before every epoch we reset every random generator to `SEED + epoch`. Experiments A and B then get the identical batch order and identical augmentations, and a run that is stopped and resumed continues exactly as if it had never stopped.
""")
code(r"""
class CachedImages(Dataset):
    # Serves (image tensor, label number) pairs from the in-memory cache
    def __init__(self, arrays, labels, transform):
        self.arrays = arrays
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = Image.fromarray(self.arrays[i])           # numbers -> picture again
        return self.transform(image), self.labels[i]


def seed_worker(worker_id):
    # PyTorch's recipe: each background worker seeds numpy and random from its own (already reproducible) torch seed
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


loader_rng = {"skin": torch.Generator(), "vehicle": torch.Generator()}   # one random generator per training loader


def set_epoch_seed(epoch):
    # Reset every random generator for this epoch: same epoch -> same batches and augmentations, in A and in B
    random.seed(SEED + epoch)
    np.random.seed(SEED + epoch)
    torch.manual_seed(SEED + epoch)
    loader_rng["skin"].manual_seed(SEED + epoch)
    loader_rng["vehicle"].manual_seed(SEED + 1000 + epoch)


def make_loader(domain, split):
    df = tables[(domain, split)]
    training = split == "train"
    dataset = CachedImages(cache[(domain, split)], df["label_idx"].tolist(), TRAIN_TF[domain] if training else eval_tf)
    return DataLoader(dataset,
                      batch_size=BATCH[domain] if training else 128,
                      shuffle=training,                   # new random order every epoch (training only)
                      drop_last=training,                 # skip the last incomplete batch, so both domains have 152 steps
                      generator=loader_rng[domain] if training else None,
                      num_workers=NUM_WORKERS,
                      worker_init_fn=seed_worker,
                      pin_memory=DEVICE.type == "cuda")   # faster copies to the GPU


train_loaders = {d: make_loader(d, "train") for d in DOMAINS}
val_loaders = {d: make_loader(d, "val") for d in DOMAINS}
STEPS_PER_EPOCH = len(train_loaders["vehicle"])
assert len(train_loaders["skin"]) == STEPS_PER_EPOCH, "the two domains must have the same number of steps"

images, labels = next(iter(train_loaders["skin"]))
print(f"{STEPS_PER_EPOCH} steps per epoch | one skin batch: {tuple(images.shape)} (images x colours x height x width), "
      f"labels {labels[:8].tolist()} ...")
""")

# ======================================================================= 6. Models
md(r"""
## 6. The models

**What:** build Experiment A's two independent ResNet50s and Experiment B's shared ResNet50.
**Why:** this is the comparison our research question asks for.
**Concept, stem / trunk / head:** a ResNet50 has three parts.
- The **stem** (first convolution + BatchNorm + pooling, 9,536 weights) turns raw pixels into the first simple features.
- The **trunk** (four stages of residual blocks, 23.5 million weights) builds more and more abstract features.
- The **head** (one linear layer) turns the final 2,048 features into one score per class.

Lee et al.'s idea: give each domain its own input part and output part, and share the middle. So B has **two stems, one trunk, two heads**. Both stems start as copies of the ImageNet stem, and B's heads start from the same random numbers as A's heads. At step 0, B's skin path is therefore exactly A's skin model, which we check below. Any difference after training comes from training them differently.
""")
code(r"""
WEIGHTS = ResNet50_Weights.IMAGENET1K_V1 if PRETRAINED else None   # V1 weights match Phase 2's Resize(256) -> CenterCrop(224)
HEAD_SEED = {"skin": SEED + 1, "vehicle": SEED + 2}


def new_head(domain):
    # A fresh classification layer: 2,048 features in, one score per class out.
    # Fixed seed -> A and B start with IDENTICAL heads.
    torch.manual_seed(HEAD_SEED[domain])
    return nn.Linear(2048, NUM_CLASSES[domain])


def independent_resnet50(domain):
    # Experiment A: a normal ResNet50 whose 1000-class ImageNet layer is replaced by our head
    torch.manual_seed(SEED)                  # only matters without pretrained weights (the laptop test)
    model = resnet50(weights=WEIGHTS)
    model.fc = new_head(domain)
    return model


class SharedResNet(nn.Module):
    # Experiment B: one shared trunk, with its own stem and head per domain
    def __init__(self):
        super().__init__()
        torch.manual_seed(SEED)
        base = resnet50(weights=WEIGHTS)     # a normal ResNet50, which we take apart
        stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.stems = nn.ModuleDict({"skin": copy.deepcopy(stem), "vehicle": copy.deepcopy(stem)})
        self.trunk = nn.Sequential(base.layer1, base.layer2, base.layer3, base.layer4, base.avgpool, nn.Flatten())
        self.heads = nn.ModuleDict({"skin": new_head("skin"), "vehicle": new_head("vehicle")})

    def forward(self, x, domain):
        # One domain at a time (validation): stem -> shared trunk -> head
        return self.heads[domain](self.trunk(self.stems[domain](x)))

    def forward_both(self, x_skin, x_vehicle):
        # Training: both domains through the trunk in ONE pass, so its BatchNorm always sees the same skin/vehicle mix
        n_skin = len(x_skin)
        mixed = torch.cat([self.stems["skin"](x_skin), self.stems["vehicle"](x_vehicle)])
        features = self.trunk(mixed)
        return self.heads["skin"](features[:n_skin]), self.heads["vehicle"](features[n_skin:])


def count_params(module):
    return sum(p.numel() for p in module.parameters())


# Check 1: at step 0, B's path for each domain gives exactly the same outputs as A's model for that domain
check_A = {d: independent_resnet50(d).eval() for d in DOMAINS}
check_B = SharedResNet().eval()
x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    for d in DOMAINS:
        assert torch.allclose(check_A[d](x), check_B(x, d), atol=1e-5), f"{d}: B does not start where A starts"
print("check passed: at step 0, B's skin and vehicle paths are exactly A's two models")

# Check 2: parameter counts (B stores about half as many weights as A)
params_A = count_params(check_A["skin"]) + count_params(check_A["vehicle"])
params_B = count_params(check_B)
params_trunk = count_params(check_B.trunk)
params_stem = count_params(check_B.stems["skin"])
params_heads = {d: count_params(check_B.heads[d]) for d in DOMAINS}
assert (params_A, params_B) == (47_038_603, 23_540_107), (params_A, params_B)
print(f"parameters: A = {params_A:,} | B = {params_B:,} ({params_B / params_A:.1%} of A) | "
      f"trunk {params_trunk:,}, stem {params_stem:,}, heads {params_heads['skin']:,} + {params_heads['vehicle']:,}")


def latex_number(value):
    # 23540107 -> "23{,}540{,}107" (LaTeX thousands comma)
    return f"{value:,}".replace(",", "{,}")


params_table = "\n".join([
    "\\begin{tabular}{lrr}", "\\toprule",
    "Part & A: independent & B: shared \\\\", "\\midrule",
    f"Input stems & 2 $\\times$ {latex_number(params_stem)} & 2 $\\times$ {latex_number(params_stem)} \\\\",
    f"Trunk (layer1--4) & 2 $\\times$ {latex_number(params_trunk)} & {latex_number(params_trunk)} \\\\",
    f"Heads (skin + vehicle) & {latex_number(params_heads['skin'])} + {latex_number(params_heads['vehicle'])} & "
    f"{latex_number(params_heads['skin'])} + {latex_number(params_heads['vehicle'])} \\\\",
    "\\midrule",
    f"Total & {latex_number(params_A)} & {latex_number(params_B)} \\\\", "\\bottomrule", "\\end{tabular}"])
(OUT / "tables" / "params.tex").write_text(params_table + "\n")
NUMBERS.update(params_A=params_A, params_B=params_B, params_trunk=params_trunk, params_ratio=round(100 * params_B / params_A, 1))
del check_A, check_B
""")

# ======================================================================= 7. Training ingredients
md(r"""
## 7. Training ingredients: loss, optimizer, learning-rate schedule

**What:** what the models minimise, how they take steps, and how the step size changes over time.
**Concept, the loss:** *cross-entropy* measures how surprised the model is by the true label (low = confident and right). Phase 2's **class weights** make mistakes on rare classes cost more, so the model cannot ignore df or vasc. An untrained model guesses evenly, so its first loss should be close to ln 7 ≈ 1.95 for skin and ln 4 ≈ 1.39 for vehicles: a quick sanity check printed in epoch 1.
**Concept, AdamW:** gradient descent that keeps a running memory of past gradients and adapts the step size for each weight. It is the standard, robust choice for fine-tuning.
**Concept, warmup + cosine:** during epoch 1 the step size ramps up from almost zero (the new random heads produce wild gradients at first, which could damage the pretrained layers). Then it falls smoothly to zero along a cosine curve: big steps early, fine steps at the end, like hill climbing that slows down near the top.
**Concept, mixed precision (AMP):** the GPU does most maths in 16-bit numbers, about twice as fast. A `GradScaler` multiplies the loss before the backward pass so tiny gradients don't round to zero.
""")
code(r"""
TRAIN_LOSS = {d: nn.CrossEntropyLoss(weight=CLASS_WEIGHT[d].to(DEVICE)) for d in DOMAINS}   # used on the GPU
VAL_LOSS = {d: nn.CrossEntropyLoss(weight=CLASS_WEIGHT[d]) for d in DOMAINS}                # used on collected CPU outputs


def make_optimizer(model):
    # Two groups: pretrained layers (small steps) and new heads (bigger steps). Same rule for A and B.
    head_params, pretrained_params = [], []
    for name, param in model.named_parameters():
        if name.startswith("fc.") or name.startswith("heads."):
            head_params.append(param)
        else:
            pretrained_params.append(param)
    return torch.optim.AdamW([{"params": pretrained_params, "lr": LR_PRETRAINED},
                              {"params": head_params, "lr": LR_HEAD}], weight_decay=WEIGHT_DECAY)


def lr_factor(step):
    # Multiplier for the learning rate at a given step: linear warmup, then cosine decay to zero
    warmup_steps = WARMUP_EPOCHS * STEPS_PER_EPOCH
    total_steps = EPOCHS * STEPS_PER_EPOCH
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_part(model):
    # Everything one trainable model needs: the model on the GPU, its optimizer, its schedule and its gradient scaler
    model = model.to(DEVICE, memory_format=torch.channels_last)   # channels_last: a memory layout the GPU convolves faster
    optimizer = make_optimizer(model)
    return {"model": model,
            "optimizer": optimizer,
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor),
            "scaler": torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)}


def build_parts(name):
    # Experiment A trains two separate models; Experiment B trains one shared model
    if name == "A":
        return {d: make_part(independent_resnet50(d)) for d in DOMAINS}
    return {"shared": make_part(SharedResNet())}


print(f"learning rates: pretrained layers {LR_PRETRAINED}, new heads {LR_HEAD} | warmup {WARMUP_EPOCHS} epoch, "
      f"then cosine to zero over {EPOCHS} epochs | mixed precision: {USE_AMP}")
""")

# ======================================================================= 8. Train / evaluate / checkpoint
md(r"""
## 8. Training, validation and checkpoint functions

**What:** one training step for A and for B, scoring on the validation set, saving and resuming, and the epoch loop.
**Concept, one training step:** forward pass (images → scores), loss, backward pass (how each weight should change), optimizer step (change them a little), schedule step (update the step size).
**Concept, BatchNorm in B:** BatchNorm rescales a layer's outputs with the batch's mean and spread (a z-score, like standardising a pandas column). In B the trunk's 52 BatchNorm layers are shared, so each B step sends its 46 skin + 64 vehicle images through the trunk **together**: the statistics always come from the same mix, in training and at validation.
**Concept, checkpoints:** after every epoch we save the whole search state (weights, the optimizer's memory, the position in the schedule). A stopped run then continues exactly where it was, like saving a search's frontier.
**Concept, model selection:** after every epoch we score the validation set and keep the best epoch so far (like elitism in a genetic algorithm). A keeps each model's own best epoch. B is one model serving both domains, so it keeps the epoch with the best **average** macro-F1 of the two.
""")
code(r"""
def to_device(x, y):
    return x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last), y.to(DEVICE, non_blocking=True)


def autocast():
    # Mixed precision on the GPU; does nothing on a CPU
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP)


def optimizer_step(part, loss):
    if not torch.isfinite(loss):
        raise RuntimeError("the loss became NaN/inf: set USE_AMP = False for BOTH experiments and rerun")
    part["optimizer"].zero_grad(set_to_none=True)   # forget the previous step's gradients
    part["scaler"].scale(loss).backward()           # backward pass: compute how every weight should change
    part["scaler"].step(part["optimizer"])          # change the weights a little
    part["scaler"].update()
    part["scheduler"].step()                        # move along the learning-rate schedule


def train_step_A(parts, xs, ys, xv, yv):
    # Experiment A: the skin batch trains the skin model, the vehicle batch trains the vehicle model
    losses = {}
    for domain, x, y in [("skin", xs, ys), ("vehicle", xv, yv)]:
        part = parts[domain]
        with autocast():
            loss = TRAIN_LOSS[domain](part["model"](x), y)
        optimizer_step(part, loss)
        losses[domain] = loss.item()
    return losses


def train_step_B(parts, xs, ys, xv, yv):
    # Experiment B: both batches through the shared model, loss = skin loss + vehicle loss (equal weights)
    part = parts["shared"]
    with autocast():
        out_skin, out_vehicle = part["model"].forward_both(xs, xv)
        loss_skin = TRAIN_LOSS["skin"](out_skin, ys)
        loss_vehicle = TRAIN_LOSS["vehicle"](out_vehicle, yv)
        loss = loss_skin + loss_vehicle
    optimizer_step(part, loss)
    return {"skin": loss_skin.item(), "vehicle": loss_vehicle.item()}


def model_for(parts, domain):
    return parts[domain]["model"] if domain in parts else parts["shared"]["model"]


def predict(model, loader, domain):
    # Run the model over a whole validation set; returns all scores (logits) and true labels
    model.eval()                                     # evaluation mode: BatchNorm uses its stored statistics
    all_logits, all_labels = [], []
    with torch.no_grad():                            # no gradients needed: faster, less memory
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            with autocast():
                logits = model(x, domain) if isinstance(model, SharedResNet) else model(x)
            all_logits.append(logits.float().cpu())
            all_labels.append(y)
    model.train()
    return torch.cat(all_logits), torch.cat(all_labels)


def scores(logits, labels, domain):
    predicted, true = logits.argmax(dim=1).numpy(), labels.numpy()
    return {"val_loss": float(VAL_LOSS[domain](logits, labels)),
            "macro_f1": float(f1_score(true, predicted, average="macro", labels=list(range(NUM_CLASSES[domain])),
                                       zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(true, predicted)),
            "acc": float(accuracy_score(true, predicted))}


def save_atomically(state, path):
    # Write to a temporary file, then rename: a crash can never leave half a checkpoint behind
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def save_checkpoint(path, parts, epochs_done, history, best):
    parts_state = {}
    for name, part in parts.items():
        parts_state[name] = {key: part[key].state_dict() for key in ["model", "optimizer", "scheduler", "scaler"]}
    save_atomically({"epochs_done": epochs_done, "history": history, "best": best, "parts": parts_state}, path)


def load_checkpoint(path, parts):
    state = torch.load(path, map_location=DEVICE, weights_only=False)    # our own file, so loading it fully is safe
    for name, part in parts.items():
        for key in ["model", "optimizer", "scheduler", "scaler"]:
            part[key].load_state_dict(state["parts"][name][key])
    return state["epochs_done"], state["history"], state["best"]


def update_best(name, parts, epoch, rows, best):
    # Keep the best epoch so far (ties keep the earlier epoch). Best weights are saved separately for Phase 4.
    if name == "A":
        candidates = [(row["domain"], row["macro_f1"], parts[row["domain"]]["model"]) for row in rows]
    else:
        mean_f1 = (rows[0]["macro_f1"] + rows[1]["macro_f1"]) / 2
        candidates = [("shared", mean_f1, parts["shared"]["model"])]
    for key, value, model in candidates:
        if value > best.get(key, {"macro_f1": -1.0})["macro_f1"]:
            best[key] = {"epoch": epoch, "macro_f1": value}
            file_name = f"A_{key}_best.pt" if name == "A" else "B_best.pt"
            save_atomically({"model": model.state_dict(), "epoch": epoch}, CKPT / file_name)


def run_experiment(name, stop_after=None):
    # Train experiment "A" or "B" for EPOCHS epochs, resuming from its last checkpoint if one exists
    parts = build_parts(name)
    last_path = CKPT / f"{name}_last.pt"
    epochs_done, history, best = 0, [], {}
    if last_path.exists():
        epochs_done, history, best = load_checkpoint(last_path, parts)
        print(f"{name}: found a checkpoint, resuming at epoch {epochs_done + 1}" if epochs_done < EPOCHS
              else f"{name}: all {EPOCHS} epochs already done (loaded from the checkpoint)")
    train_step = train_step_A if name == "A" else train_step_B
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(epochs_done + 1, EPOCHS + 1):
        set_epoch_seed(epoch)
        start = time.time()
        loss_sum = {d: 0.0 for d in DOMAINS}
        for step, ((xs, ys), (xv, yv)) in enumerate(zip(train_loaders["skin"], train_loaders["vehicle"])):
            xs, ys = to_device(xs, ys)
            xv, yv = to_device(xv, yv)
            losses = train_step(parts, xs, ys, xv, yv)
            for d in DOMAINS:
                loss_sum[d] += losses[d]
            if epoch == 1 and step == 0:
                print(f"{name} first-step loss: skin {losses['skin']:.2f} (an even guess would be ln 7 = 1.95), "
                      f"vehicle {losses['vehicle']:.2f} (ln 4 = 1.39)")
        train_seconds = time.time() - start

        rows = []
        for d in DOMAINS:
            logits, labels = predict(model_for(parts, d), val_loaders[d], d)
            rows.append({"experiment": name, "epoch": epoch, "domain": d,
                         "train_loss": loss_sum[d] / STEPS_PER_EPOCH, **scores(logits, labels, d)})
        epoch_seconds = time.time() - start
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0.0
        lr_now = list(parts.values())[0]["optimizer"].param_groups[0]["lr"]
        for row in rows:
            row.update(train_seconds=train_seconds, val_seconds=epoch_seconds - train_seconds,
                       epoch_seconds=epoch_seconds, peak_gb=peak_gb, lr_pretrained=lr_now)
        history += rows
        update_best(name, parts, epoch, rows, best)
        save_checkpoint(last_path, parts, epoch, history, best)

        summary = " | ".join(f"{r['domain']}: loss {r['train_loss']:.3f}/{r['val_loss']:.3f}, macro-F1 {r['macro_f1']:.1%}, "
                             f"bal. acc {r['bal_acc']:.1%}" for r in rows)
        print(f"{name} epoch {epoch:2d}/{EPOCHS} | {summary} | {epoch_seconds:.0f} s")
        if stop_after is not None and epoch >= stop_after:
            break

    del parts
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return history
""")

# ======================================================================= 9. QUICK self-test
md(r"""
## 9. Dry-run self-test (only when `QUICK = True`)

**What:** train A for one epoch, then start A again: it must find its checkpoint and continue at epoch 2. Then train B for two epochs, and project how long the real run will take.
**Why:** on Kaggle a long run can stop (time limit, lost connection). This proves resuming works *before* we rely on it, and the projection tells us the real run fits the time budget.
""")
code(r"""
if QUICK:
    print("Resume test: train A for 1 epoch, then start A again; it must continue at epoch 2")
    run_experiment("A", stop_after=1)
    history_A = run_experiment("A")
    epochs_logged = [row["epoch"] for row in history_A if row["domain"] == "skin"]
    saved = torch.load(CKPT / "A_last.pt", map_location="cpu", weights_only=False)
    assert epochs_logged == [1, 2], epochs_logged
    assert saved["parts"]["skin"]["scheduler"]["last_epoch"] == 2 * STEPS_PER_EPOCH
    print("resume test passed: history has epochs [1, 2] and the schedule continued where it stopped\n")
    history_B = run_experiment("B")

    # Projection for the real run, from epoch 2 (epoch 1 includes one-off GPU warm-up)
    full_val = full_size[("skin", "val")] + full_size[("vehicle", "val")]
    quick_val = len(tables[("skin", "val")]) + len(tables[("vehicle", "val")])
    seconds_per_epoch = 0.0
    for history in [history_A, history_B]:
        row = [r for r in history if r["epoch"] == 2 and r["domain"] == "skin"][0]
        seconds_per_epoch += row["train_seconds"] / STEPS_PER_EPOCH * STEPS + row["val_seconds"] * full_val / quick_val
    cache_seconds_full = CACHE_SECONDS * sum(full_size.values()) / sum(len(df) for df in tables.values())
    projected = (seconds_per_epoch * FULL_EPOCHS + cache_seconds_full) / 60
    print(f"projected real run: about {projected:.0f} minutes for A and B together (plus a few minutes of setup)")
else:
    print("QUICK = False: real run, skipping the dry-run self-test")
""")

# ======================================================================= 10/11. Experiments
md(r"""
## 10. Experiment A: two independent ResNet50s

**What:** train the skin model and the vehicle model for 12 epochs, each on its own domain only (same batches as B, Section 2b).
**Output:** one line per epoch with each domain's training/validation loss, validation macro-F1 and balanced accuracy, and the time.
""")
code(r"""
history_A = run_experiment("A")
""")
md(r"""
## 11. Experiment B: one shared ResNet50

**What:** train the shared model for 12 epochs on both domains together: every step sends 46 skin + 64 vehicle images through it, and the two losses are added with equal weight.
""")
code(r"""
history_B = run_experiment("B")
""")

# ======================================================================= 12. Validation results
md(r"""
## 12. Validation results

**What:** reload each experiment's chosen checkpoint, score the validation set again, and compare A with B and with a model that always predicts the most common class.
**Why:** reloading proves the saved checkpoints really reproduce the logged scores (Phase 4 will use these files on the test set).
**How to read it:** macro-F1 and balanced accuracy are our primary metrics (Phase 2 showed that plain accuracy rewards ignoring rare classes). Validation sets are small for rare skin classes (only 24 df and 13 vasc images), so differences of a point or two can be noise; Phase 4 will test them properly.
""")
code(r"""
history = pd.DataFrame(history_A + history_B)


def load_best_model(file_name, model):
    state = torch.load(CKPT / file_name, map_location=DEVICE, weights_only=False)   # our own file
    model.load_state_dict(state["model"])
    return model.to(DEVICE, memory_format=torch.channels_last), state["epoch"]


chosen_models, chosen_epoch = {}, {}
for d in DOMAINS:
    chosen_models[("A", d)], chosen_epoch[("A", d)] = load_best_model(f"A_{d}_best.pt", independent_resnet50(d))
shared_model, shared_epoch = load_best_model("B_best.pt", SharedResNet())
for d in DOMAINS:
    chosen_models[("B", d)], chosen_epoch[("B", d)] = shared_model, shared_epoch

results, val_logits = {}, {}
for (exp, d), model in chosen_models.items():
    logits, labels = predict(model, val_loaders[d], d)
    val_logits[(exp, d)] = (logits, labels)
    results[(exp, d)] = scores(logits, labels, d)
    logged = history[(history.experiment == exp) & (history.domain == d) & (history.epoch == chosen_epoch[(exp, d)])].iloc[0]
    assert abs(results[(exp, d)]["macro_f1"] - logged["macro_f1"]) < 0.01, f"{exp} {d}: reloaded score differs from the log"
    # Save every validation prediction with its class probabilities (Phase 4 error analysis starts here)
    probabilities = torch.softmax(logits, dim=1).numpy()
    predictions = tables[(d, "val")][["image_id", "label"]].copy()
    predictions["predicted"] = [CLASS_NAMES[d][i] for i in logits.argmax(dim=1).tolist()]
    for i, c in enumerate(CLASS_NAMES[d]):
        predictions[f"prob_{c}"] = probabilities[:, i].round(4)
    predictions.to_csv(OUT / f"val_predictions_{exp}_{d}.csv", index=False)
print("reloaded checkpoints reproduce their logged validation scores")

# Baseline: always predict the most common training class
baseline = {}
for d in DOMAINS:
    majority = int(tables[(d, "train")]["label_idx"].mode()[0])
    labels = torch.tensor(tables[(d, "val")]["label_idx"].values)
    always_majority = torch.zeros(len(labels), NUM_CLASSES[d])
    always_majority[:, majority] = 1.0
    baseline[d] = scores(always_majority, labels, d)

last = {(r.experiment, r.domain): r.macro_f1 for r in history[history.epoch == EPOCHS].itertuples()}
rows = []
for d in DOMAINS:
    rows.append({"domain": d, "model": "majority class", **{k: baseline[d][k] for k in ["macro_f1", "bal_acc", "acc"]}})
    for exp in ["A", "B"]:
        rows.append({"domain": d, "model": exp, **{k: results[(exp, d)][k] for k in ["macro_f1", "bal_acc", "acc"]},
                     "chosen_epoch": chosen_epoch[(exp, d)], "macro_f1_last_epoch": last[(exp, d)]})
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))

for d in DOMAINS:
    per_class = pd.DataFrame({exp: f1_score(val_logits[(exp, d)][1].numpy(), val_logits[(exp, d)][0].argmax(1).numpy(),
                                            average=None, labels=list(range(NUM_CLASSES[d])), zero_division=0)
                              for exp in ["A", "B"]}, index=CLASS_NAMES[d])
    print(f"\n{d}: F1 per class (validation)")
    print(per_class.round(3).to_string())


def pct(x):
    return f"{100 * x:.1f}"


def signed(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(100 * x):.1f}"


latex = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Domain & Model & Macro-F1 & Bal.\\ acc. & Accuracy & Chosen epoch & Macro-F1, last epoch \\\\", "\\midrule"]
for d in DOMAINS:
    a, b, base = results[("A", d)], results[("B", d)], baseline[d]
    latex.append(f"{'Skin' if d == 'skin' else 'Vehicle'} & Majority class & {pct(base['macro_f1'])} & {pct(base['bal_acc'])} "
                 f"& {pct(base['acc'])} & -- & -- \\\\")
    for exp, r in [("A: independent", a), ("B: shared", b)]:
        key = (exp[0], d)
        latex.append(f" & {exp} & {pct(r['macro_f1'])} & {pct(r['bal_acc'])} & {pct(r['acc'])} & {chosen_epoch[key]} "
                     f"& {pct(last[key])} \\\\")
    latex.append(f" & B $-$ A & {signed(b['macro_f1'] - a['macro_f1'])} & {signed(b['bal_acc'] - a['bal_acc'])} "
                 f"& {signed(b['acc'] - a['acc'])} & & {signed(last[('B', d)] - last[('A', d)])} \\\\")
    latex.append("\\midrule" if d == "skin" else "\\bottomrule")
latex.append("\\end{tabular}")
(OUT / "tables" / "val_results.tex").write_text("\n".join(latex) + "\n")
print("saved tables/val_results.tex")
""")

# ======================================================================= 13. Figures
md(r"""
## 13. Figures: training curves and confusion matrices

**What:** loss and validation macro-F1 per epoch for A and B in each domain, and validation confusion matrices.
**How to read the curves:** training loss should fall steadily. If validation loss starts rising while training loss keeps falling, the model is memorising the training images (**overfitting**); the circle marks the epoch each experiment chose.
**How to read a confusion matrix:** row = true class, column = predicted class, each row as percentages. The diagonal is "correct"; bright cells off the diagonal show which classes get confused.
""")
code(r"""
DOMAIN_COLOUR = {"skin": "#b5523b", "vehicle": "#3b6fb5"}
EXP_LABEL = {"A": "A: independent", "B": "B: shared"}

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
for r, d in enumerate(DOMAINS):
    for exp in ["A", "B"]:
        colour = "#8a8a8a" if exp == "A" else DOMAIN_COLOUR[d]
        h = history[(history.experiment == exp) & (history.domain == d)]
        axes[r, 0].plot(h.epoch, h.train_loss, color=colour, label=f"{exp} train")
        axes[r, 0].plot(h.epoch, h.val_loss, color=colour, linestyle="--", label=f"{exp} validation")
        axes[r, 1].plot(h.epoch, 100 * h.macro_f1, color=colour, marker="o", markersize=3, label=EXP_LABEL[exp])
        chosen = chosen_epoch[(exp, d)]
        axes[r, 1].scatter([chosen], [100 * h[h.epoch == chosen].macro_f1.iloc[0]], s=90, facecolors="none",
                           edgecolors=colour, linewidths=1.5)
    axes[r, 0].set_title(f"{d}: class-weighted loss")
    axes[r, 1].set_title(f"{d}: validation macro-F1 (circle = chosen epoch)")
    axes[r, 0].set_ylabel("loss")
    axes[r, 1].set_ylabel("macro-F1 (%)")
    for ax in axes[r]:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))   # whole epochs only on the axis
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figures" / "training_curves.pdf"); plt.show()

fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
for r, d in enumerate(DOMAINS):
    for c, exp in enumerate(["A", "B"]):
        logits, labels = val_logits[(exp, d)]
        matrix = confusion_matrix(labels.numpy(), logits.argmax(1).numpy(), labels=list(range(NUM_CLASSES[d])),
                                  normalize="true")
        matrix = np.nan_to_num(matrix)              # a class missing from a tiny dry-run sample gives 0/0
        ax = axes[r, c]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        names = CLASS_NAMES[d]
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > 0.5 else "black")
        ax.set_title(f"{d}, {EXP_LABEL[exp]}")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
fig.tight_layout()
fig.savefig(OUT / "figures" / "confusion_val.pdf"); plt.show()
""")

# ======================================================================= 14. Exports
md(r"""
## 14. Exports for the report and for Phase 4

**What:** the full training history, every setting used, the numbers the report quotes, and one zip with everything except the large checkpoint files.
**Why:** as in Phase 2, the report reads its numbers from a generated file (`numbers_phase3.tex`), so it can never disagree with this notebook. The checkpoints stay in this notebook's output, where Phase 4 can attach them.
""")
code(r"""
history.to_csv(OUT / "history.csv", index=False)
with open(OUT / "history.json", "w") as f:
    json.dump(history_A + history_B, f, indent=1)

run_config = {
    "seed": SEED, "epochs": EPOCHS, "steps_per_epoch": STEPS_PER_EPOCH, "batch": BATCH,
    "optimizer": "AdamW", "lr_pretrained": LR_PRETRAINED, "lr_head": LR_HEAD, "weight_decay": WEIGHT_DECAY,
    "schedule": f"linear warmup for {WARMUP_EPOCHS} epoch, then cosine decay to zero, stepped every batch",
    "loss": "cross-entropy with Phase 2 class weights; Experiment B adds the two domain losses with equal weight",
    "joint_training": "every step: one skin batch and one vehicle batch; B sends both through the shared trunk in one pass",
    "selection": "A: each model's best validation macro-F1 epoch; B: best mean of the two domains' macro-F1",
    "weights": "IMAGENET1K_V1" if PRETRAINED else None, "mixed_precision": USE_AMP, "channels_last": True,
    "cache_shorter_side": CACHE_SIDE, "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
    "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "quick": QUICK,
}
with open(OUT / "run_config.json", "w") as f:
    json.dump(run_config, f, indent=2)

# Numbers for the report, as LaTeX commands (letters only in the names)
TOKEN = {"skin": "Skin", "vehicle": "Veh"}
report_numbers = {}
for d in DOMAINS:
    t = TOKEN[d]
    for k, name in [("macro_f1", "MacroF"), ("bal_acc", "BalAcc"), ("acc", "Acc")]:
        report_numbers[f"base{t}{name}"] = pct(baseline[d][k])
        report_numbers[f"A{t}{name}"] = pct(results[("A", d)][k])
        report_numbers[f"B{t}{name}"] = pct(results[("B", d)][k])
        report_numbers[f"D{t}{name}"] = signed(results[("B", d)][k] - results[("A", d)][k])
    for exp in ["A", "B"]:
        report_numbers[f"{exp}{t}Epoch"] = chosen_epoch[(exp, d)]
        report_numbers[f"{exp}{t}LastMacroF"] = pct(last[(exp, d)])
    report_numbers[f"val{t}"] = latex_number(len(tables[(d, "val")]))
for exp in ["A", "B"]:
    h = history[(history.experiment == exp) & (history.domain == "skin")]
    report_numbers[f"epochTime{exp}"] = round(h.epoch_seconds.mean())
    report_numbers[f"trainMin{exp}"] = round(h.epoch_seconds.sum() / 60, 1)
    report_numbers[f"peakMem{exp}"] = round(h.peak_gb.max(), 1)
report_numbers.update({
    "paramsA": latex_number(params_A), "paramsB": latex_number(params_B), "paramsTrunk": latex_number(params_trunk),
    "paramsRatio": NUMBERS["params_ratio"], "epochs": EPOCHS, "stepsPerEpoch": STEPS_PER_EPOCH,
    "batchSkin": BATCH["skin"], "batchVeh": BATCH["vehicle"], "lrPretrained": f"{LR_PRETRAINED:g}", "lrHead": f"{LR_HEAD:g}",
    "weightDecay": f"{WEIGHT_DECAY:g}", "warmupEpochs": WARMUP_EPOCHS, "seed": SEED,
    "cacheGB": NUMBERS["cache_gb"], "cacheMin": NUMBERS["cache_minutes"],
    "speedOriginal": NUMBERS["speed_original"], "speedCached": NUMBERS["speed_cached"],
    "gpuName": run_config["device"], "torchVersion": torch.__version__, "torchvisionVersion": torchvision.__version__,
    "cudaVersion": torch.version.cuda or "none",
})
lines = ["% Generated by the Phase 3 notebook. Do not edit by hand: rerun the notebook instead."]
lines += ["\\newcommand{\\" + name + "}{" + str(value) + "}" for name, value in report_numbers.items()]
(OUT / "numbers_phase3.tex").write_text("\n".join(lines) + "\n")

# One zip with everything except the checkpoints (those stay in the notebook output for Phase 4)
final_zip = OUT / "F26-8_phase3_outputs.zip"
final_zip.unlink(missing_ok=True)
with zipfile.ZipFile(final_zip, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        relative = path.relative_to(OUT)
        skip = path.suffix in {".pt", ".tmp", ".zip"} or any(p.startswith(".") or p == "quick" for p in relative.parts)
        if path.is_file() and not skip:
            archive.write(path, relative)
print(f"{final_zip.name}: {final_zip.stat().st_size / 1e6:.1f} MB")
print("files written:")
for path in sorted(OUT.rglob("*")):
    if path.is_file() and not any(p.startswith(".") for p in path.relative_to(OUT).parts):
        print(f"  {path.relative_to(OUT)}  ({path.stat().st_size / 1e6:.1f} MB)")
""")

md(r"""
## Summary

- **Implemented:** Experiment A (two independent ImageNet-pretrained ResNet50s) and Experiment B (one shared ResNet50 trunk with a stem and head per domain, after Lee et al. 2018), in PyTorch.
- **Controlled comparison:** both experiments use the Phase 2 splits, transforms and class weights, the same batches in the same order, the same optimizer, schedule, epochs and seed. The only difference is the sharing.
- **Shown here:** both models train and are scored on the validation set; checkpoints save, resume and reproduce their scores.
- **Phase 4 adds:** the untouched test set, AUC, robustness to rotation/noise/brightness, and training/inference cost.
""")

notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                 "language_info": {"name": "python"}},
    "cells": cells,
}
target = Path(__file__).resolve().parent / "F26-8.ipynb"
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", target, "with", len(cells), "cells")
