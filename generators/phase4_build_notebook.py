"""Builds phase4/F26-8.ipynb (Phase 4: Evaluation & Analysis). Run: python build_notebook.py"""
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
# F26-8 · Phase 4: Evaluation & Analysis

**AI2002 Artificial Intelligence, Fall 2026 · Group 8 (BSE-5A) · Track B: Research & Development**

**Research question:** does sharing one ResNet50 between skin-lesion and vehicle images (hard parameter sharing, Lee et al. 2018) improve, keep or reduce each domain's performance, compared with two independent ResNet50s?

Phase 3 trained both experiments and saved their chosen checkpoints. **This notebook trains nothing.** It loads those
checkpoints and gives them their final exam: the **test split that no phase has ever opened**, held back since Phase 2.
It then analyses errors, checks for bias, measures robustness and cost, and tests whether the A-vs-B gap is real or noise.

| Experiment | Model | Checkpoint (from Phase 3) |
| --- | --- | --- |
| **A** (baseline) | two independent ImageNet-pretrained ResNet50s | `A_skin_best.pt` (epoch 12), `A_vehicle_best.pt` (epoch 11) |
| **B** (shared) | one shared ResNet50 trunk, with its own input stem and head per domain | `B_best.pt` (epoch 8) |

**How to run on Kaggle**
1. **Add Input:** `kmader/skin-cancer-mnist-ham10000`, `iamsandeepprasad/vehicle-data-set`, our Phase 2 outputs
   (`saadmehmood56/f26-8-phase-2-outputs`), **and the Phase 3 notebook's output** (Add Input → Your Work → the Phase 3
   notebook, the version that did the real run).
2. **Settings:** Accelerator **GPU T4 x2**. Internet is not needed (nothing is downloaded: the weights come from our checkpoints).
3. **Dry run:** set `QUICK = True` and Run All (a few minutes). The dry run rehearses every step **on the validation split**,
   so the test set is still untouched when the real run starts.
4. **Real run:** set `QUICK = False`, then **Save Version → Save & Run All** (about 20–30 minutes).

**The one-use rule:** our Phase 2 report promised the test split would be used exactly once. This committed run is that
once. Whatever numbers come out are the results; nothing may be tuned afterwards.
Every code cell has a short note above it: **What** it does, **Why** we need it, and the **Concept** behind it.
""")

# ======================================================================= 1. Setup
md(r"""
## 1. Setup

**What:** libraries, every setting in one place, and finding the four inputs (two datasets, the Phase 2 splits, the Phase 3 checkpoints).
**Why:** one settings block, and inputs found by name rather than by hard-coded paths, exactly as in Phases 2 and 3.
**Concept, evaluation only:** training searched for good weights; evaluation just asks "how good are the weights we found?".
No gradients, no optimizer, no randomness that matters (the model's answer to an image is fixed) — except where we *add*
randomness on purpose: the bootstrap (Section 8) and the noise robustness test (Section 10), both seeded.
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
from torchvision.models import resnet50
from torchvision.transforms import v2 as T
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

warnings.filterwarnings("ignore", category=UserWarning)   # hide harmless library notices (real errors still show)
NOTEBOOK_START = time.time()

# ---- The one switch you change ----------------------------------------------------------------------
QUICK = False      # True = dry run that rehearses everything on the VALIDATION split; False = the real test-set run

# ---- Settings used everywhere ------------------------------------------------------------------------
# (The os.environ lines only exist so we could test this notebook on fake data on a laptop; on Kaggle the defaults apply.)
if os.environ.get("QUICK") == "1":
    QUICK = True
SEED = 42                    # same seed as Phases 2 and 3
QUICK_N = int(os.environ.get("QUICK_N", 150))        # images per domain in the dry run
BOOT_N = int(os.environ.get("BOOT_N", 10_000))       # bootstrap resamples (Section 8)
if QUICK:
    BOOT_N = min(BOOT_N, 300)
EVAL_BATCH = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CACHE_SIDE = 256             # cached images keep their shorter side at 256 px, matching Phase 2's Resize(256)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"    # the same mixed precision our Phase 3 evaluation used
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 2 if DEVICE.type == "cuda" else 0))

# ---- Where the data is, and where results go ---------------------------------------------------------
INPUT_ROOT = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))
OUT = Path(os.environ.get("OUTPUT_ROOT", "/kaggle/working"))
if QUICK:
    OUT = OUT / "quick"                      # dry-run files never mix with the real results
for folder in [OUT / "figures", OUT / "tables"]:
    folder.mkdir(parents=True, exist_ok=True)


def find_first(name, want_folder=False):
    # Search every input folder for this file (or folder) name; Kaggle's mount paths can change, so never hard-code them.
    # Anything inside a "quick" folder is a dry-run leftover, never a real input.
    for path in sorted(INPUT_ROOT.rglob(name)):
        if path.is_dir() == want_folder and "quick" not in path.parts:
            return path
    raise FileNotFoundError(f"Could not find '{name}'. Did you add all four inputs?")


HAM_ROOT = find_first("HAM10000_metadata.csv").parent      # the skin dataset
VEH_ROOT = find_first("cardataset", want_folder=True)      # the vehicle dataset
SPLITS = find_first("label_maps.json").parent              # our Phase 2 outputs: split tables and label maps
CKPT_SRC = find_first("B_best.pt").parent                  # the Phase 3 checkpoints folder
D3_OUT = CKPT_SRC.parent                                   # the Phase 3 output root: history.csv, run_config.json

if sys.platform.startswith("linux"):
    mp.set_start_method("fork", force=True)    # background workers share the image cache instead of copying it
torch.backends.cudnn.benchmark = True
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})

d3_history = pd.read_csv(D3_OUT / "history.csv")           # Phase 3's epoch-by-epoch log (validation scores, times)
d3_config = json.loads((D3_OUT / "run_config.json").read_text())
assert not d3_config["quick"], "the attached Phase 3 output is a QUICK dry run, not the real training run"

print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "no GPU (fine for the laptop test only)")
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("skin data    :", HAM_ROOT)
print("vehicle data :", VEH_ROOT)
print("Phase 2 data :", SPLITS)
print("Phase 3 ckpts:", CKPT_SRC)
if QUICK:
    print("\n*** QUICK DRY RUN: rehearses on the VALIDATION split; the test set stays untouched. ***")
NUMBERS = {}      # every number the report quotes is collected here; Section 13 turns it into numbers_phase4.tex
""")

# ======================================================================= 2. Splits
md(r"""
## 2. Load the splits — the test set is opened for the first time

**What:** read the Phase 2 split tables. The real run loads the **test** tables, which no notebook has opened before;
the dry run loads the validation tables instead. Train and validation tables are read only for two safety checks, then dropped.
**Why the checks:** (1) no lesion or vehicle group in the evaluated split may appear in training or validation — otherwise the
exam would contain questions the model has already seen; (2) the majority-class baseline needs to know the most common
*training* class.
**Concept, why a test set at all:** in Phase 3 we used the validation set to *choose* epochs. A score you optimise stops being
a fair measurement (like grading students on the exact questions they practised). The test set took part in no choice,
so its scores are our only unbiased estimate of real-world performance.
""")
code(r"""
label_maps = json.loads((SPLITS / "label_maps.json").read_text())
DOMAINS = ["skin", "vehicle"]
CSV_NAME = {"skin": "ham10000", "vehicle": "vehicle"}
GROUP_COLUMN = {"skin": "lesion_id", "vehicle": "group_id"}
CLASS_NAMES = {d: sorted(label_maps[d], key=label_maps[d].get) for d in DOMAINS}   # in label-number order
NUM_CLASSES = {d: len(CLASS_NAMES[d]) for d in DOMAINS}
SPLIT_USED = "val" if QUICK else "test"

# Rebuild every image path from its id, as in Phase 3 (mount folders can change between notebooks)
skin_path_of = {}
for path in sorted(HAM_ROOT.rglob("*.jpg")):       # sorted: the uppercase copy comes first, the one Phase 2 kept
    if path.stem not in skin_path_of:
        skin_path_of[path.stem] = str(path)


def load_split(domain, split):
    df = pd.read_csv(SPLITS / f"{CSV_NAME[domain]}_{split}.csv")
    if domain == "skin":
        df["path"] = df["image_id"].map(skin_path_of)
    else:
        df["path"] = [str(VEH_ROOT / image_id) for image_id in df["image_id"]]
    return df


tables, majority_class, train_val_groups = {}, {}, {}
for domain in DOMAINS:
    train = load_split(domain, "train")
    val = load_split(domain, "val")
    majority_class[domain] = int(train["label_idx"].mode()[0])
    train_val_groups[domain] = set(train[GROUP_COLUMN[domain]]) | (set(val[GROUP_COLUMN[domain]]) if SPLIT_USED == "test" else set())

    df = val if QUICK else load_split(domain, "test")
    if os.environ.get("SKIP_SIZE_CHECK") != "1":
        expected = {("skin", "val"): 1542, ("skin", "test"): 1467, ("vehicle", "val"): 2088, ("vehicle", "test"): 2090}
        assert len(df) == expected[(domain, SPLIT_USED)], f"{domain} {SPLIT_USED}: wrong size. Attach the LATEST Phase 2 outputs."
    assert df["path"].notna().all() and all(Path(p).exists() for p in df["path"]), f"{domain}: files missing"
    assert (df["label"].map(label_maps[domain]) == df["label_idx"]).all(), "labels and label numbers disagree"
    # The leak check: not one group of the evaluated split was available while training or choosing epochs
    overlap = set(df[GROUP_COLUMN[domain]]) & train_val_groups[domain]
    assert not overlap, f"{domain}: {len(overlap)} groups leak into the evaluated split"

    if QUICK:
        df = df.sample(min(QUICK_N, len(df)), random_state=SEED)
    tables[domain] = df.reset_index(drop=True)
    print(f"{domain:7s} {SPLIT_USED}: {len(tables[domain]):,} images, "
          f"{tables[domain][GROUP_COLUMN[domain]].nunique():,} groups | no overlap with train{'/val' if SPLIT_USED == 'test' else ''}")

TRUE = {d: tables[d]["label_idx"].to_numpy() for d in DOMAINS}
NUMBERS.update(test_skin=len(tables["skin"]), test_vehicle=len(tables["vehicle"]))
print(f"majority training class: skin = {CLASS_NAMES['skin'][majority_class['skin']]}, "
      f"vehicle = {CLASS_NAMES['vehicle'][majority_class['vehicle']]}")
""")

# ======================================================================= 3. Transforms and cache
md(r"""
## 3. Evaluation transform and image cache

**What:** Phase 2's evaluation transform, unchanged, and the Phase 3 image cache (every image opened once, kept at
256 px shorter side). The same equality check as in Phase 3 proves the cache changes nothing the model sees.
**Why unchanged:** the exam must show the models the same kind of input they were validated on. Any new preprocessing here
would make the test scores incomparable with Phase 3.
""")
code(r"""
def load_rgb(path):
    # The one way we open images (as in Phases 2 and 3): apply the camera's rotation flag, then make it 3-channel RGB
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


eval_tf = T.Compose([
    T.Resize(256), T.CenterCrop(224),
    T.ToImage(), T.ToDtype(torch.float32, scale=True),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

shrink = T.Resize(CACHE_SIDE)


def load_small(path):
    return np.asarray(shrink(load_rgb(path)))


start = time.time()
cache = {}
with ThreadPoolExecutor(max_workers=4) as pool:
    for domain in DOMAINS:
        cache[domain] = list(pool.map(load_small, tables[domain]["path"]))
CACHE_SECONDS = time.time() - start
cache_gb = sum(a.nbytes for arrays in cache.values() for a in arrays) / 1e9
print(f"cached {sum(len(v) for v in cache.values()):,} images in {CACHE_SECONDS / 60:.1f} min, using {cache_gb:.2f} GB")

for domain in DOMAINS:
    for path in tables[domain]["path"].tolist()[:10]:
        assert torch.equal(eval_tf(Image.fromarray(load_small(path))), eval_tf(load_rgb(path)))
print("evaluation inputs are identical with and without the cache")


class CachedImages(Dataset):
    # Serves (image tensor, label number) pairs from the in-memory cache
    def __init__(self, arrays, labels, transform):
        self.arrays = arrays
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.arrays[i])), self.labels[i]


def make_loader(dataset):
    # shuffle=False: predictions stay in table order, so row i of the output belongs to row i of the split table
    return DataLoader(dataset, batch_size=EVAL_BATCH, shuffle=False, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda")


eval_loaders = {d: make_loader(CachedImages(cache[d], tables[d]["label_idx"].tolist(), eval_tf)) for d in DOMAINS}
""")

# ======================================================================= 4. Models + checkpoints
md(r"""
## 4. The models, rebuilt and reloaded

**What:** the exact Phase 3 model definitions (copied, not retyped), filled with the saved checkpoint weights.
**Why the asserts:** loading is strict (every weight name must match), the parameter counts must equal Phase 3's, and each
checkpoint's epoch must be the epoch Phase 3's log says was chosen. If any of that fails, we are not evaluating the models
we trained.
**Concept, a checkpoint:** a saved dictionary of every weight in the network. Architecture code + checkpoint = the trained
model, reproduced exactly, like reconstructing a search's final state from its saved frontier.
""")
code(r"""
def new_head(domain):
    return nn.Linear(2048, NUM_CLASSES[domain])


def independent_resnet50(domain):
    # Experiment A's architecture. weights=None: the trained weights come from the checkpoint, nothing is downloaded.
    model = resnet50(weights=None)
    model.fc = new_head(domain)
    return model


class SharedResNet(nn.Module):
    # Experiment B: one shared trunk, with its own stem and head per domain (identical to the Phase 3 definition)
    def __init__(self):
        super().__init__()
        base = resnet50(weights=None)
        stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.stems = nn.ModuleDict({"skin": copy.deepcopy(stem), "vehicle": copy.deepcopy(stem)})
        self.trunk = nn.Sequential(base.layer1, base.layer2, base.layer3, base.layer4, base.avgpool, nn.Flatten())
        self.heads = nn.ModuleDict({"skin": new_head("skin"), "vehicle": new_head("vehicle")})

    def forward(self, x, domain):
        return self.heads[domain](self.trunk(self.stems[domain](x)))


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def load_checkpoint(file_name, model):
    state = torch.load(CKPT_SRC / file_name, map_location=DEVICE, weights_only=False)   # our own Phase 3 file
    model.load_state_dict(state["model"])                 # strict: every weight name and shape must match
    model = model.to(DEVICE, memory_format=torch.channels_last)
    model.eval()                                          # evaluation mode: BatchNorm uses its stored statistics
    return model, state["epoch"]


models, chosen_epoch = {}, {}
for d in DOMAINS:
    models[("A", d)], chosen_epoch[("A", d)] = load_checkpoint(f"A_{d}_best.pt", independent_resnet50(d))
shared, shared_epoch = load_checkpoint("B_best.pt", SharedResNet())
for d in DOMAINS:
    models[("B", d)], chosen_epoch[("B", d)] = shared, shared_epoch

# Check 1: the checkpoint epochs are the epochs Phase 3's own log says were best
for d in DOMAINS:
    h = d3_history[(d3_history.experiment == "A") & (d3_history.domain == d)]
    assert chosen_epoch[("A", d)] == int(h.loc[h.macro_f1.idxmax(), "epoch"]), f"A {d}: checkpoint epoch != best epoch"
h = d3_history[d3_history.experiment == "B"].groupby("epoch")["macro_f1"].mean()
assert shared_epoch == int(h.idxmax()), "B: checkpoint epoch != best mean epoch"

# Check 2: parameter counts match Phase 3 exactly
params_A = count_params(models[("A", "skin")]) + count_params(models[("A", "vehicle")])
params_B = count_params(shared)
assert (params_A, params_B) == (47_038_603, 23_540_107), (params_A, params_B)

# Phase 3's validation score at each chosen epoch (for the validation -> test comparison in Section 5)
val_score = {}
for (exp, d), epoch in chosen_epoch.items():
    row = d3_history[(d3_history.experiment == exp) & (d3_history.domain == d) & (d3_history.epoch == epoch)].iloc[0]
    val_score[(exp, d)] = {"macro_f1": row["macro_f1"], "bal_acc": row["bal_acc"], "acc": row["acc"]}

print(f"loaded: A_skin (epoch {chosen_epoch[('A', 'skin')]}), A_vehicle (epoch {chosen_epoch[('A', 'vehicle')]}), "
      f"B (epoch {shared_epoch})")
print(f"parameters: A = {params_A:,} | B = {params_B:,} ({params_B / params_A:.1%} of A)")
""")

# ======================================================================= 5. Test evaluation
md(r"""
## 5. The one-time test evaluation

**What:** run each model over the test set once, save every prediction with its class probabilities, and compute the headline
metrics: macro-F1, balanced accuracy, accuracy, and AUC-ROC. A majority-class baseline and Phase 3's validation scores give
the comparison context.
**Concept, AUC-ROC (new in Phase 4):** our other metrics judge the model's final answers. AUC judges its *confidence ranking*:
for one class, line up every image by the probability the model gives that class; AUC is the chance that a random image truly
of that class is ranked above a random image of any other class. 1.0 = perfect ranking, 0.5 = shuffling blindly. We compute it
one-vs-rest per class and average (macro), so rare classes count as much as common ones.
**Concept, the generalisation gap:** test minus validation. Validation guided our epoch choices, so a small drop on test is
normal; a large one would mean we over-fitted our choices to the validation set.
""")
code(r"""
def autocast():
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP)


def predict(model, loader, domain):
    # Run the model over a whole split; returns all scores (logits) and true labels, in table order
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            with autocast():
                logits = model(x, domain) if isinstance(model, SharedResNet) else model(x)
            all_logits.append(logits.float().cpu())
            all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def auc_per_class(true, probs, domain):
    # One-vs-rest AUC for each class; a class absent from this data (possible in tiny dry-run samples) gets NaN
    out = []
    for i in range(NUM_CLASSES[domain]):
        is_class = (true == i).astype(int)
        out.append(roc_auc_score(is_class, probs[:, i]) if 0 < is_class.sum() < len(is_class) else np.nan)
    return np.array(out)


def scores(true, predicted, domain, probs=None):
    result = {"macro_f1": float(f1_score(true, predicted, average="macro", labels=list(range(NUM_CLASSES[domain])),
                                         zero_division=0)),
              "bal_acc": float(balanced_accuracy_score(true, predicted)),
              "acc": float(accuracy_score(true, predicted))}
    if probs is not None:
        per_class = auc_per_class(true, probs, domain)
        result["auc"] = float(np.nanmean(per_class))
        if not np.isnan(per_class).any():   # when every class is present, our mean must equal sklearn's macro OvR AUC
            sk = roc_auc_score(true, probs, multi_class="ovr", average="macro", labels=list(range(NUM_CLASSES[domain])))
            assert abs(result["auc"] - sk) < 1e-9
    return result


if DEVICE.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
eval_start = time.time()
PRED, PROB, results = {}, {}, {}
for (exp, d), model in models.items():
    logits, labels = predict(model, eval_loaders[d], d)
    assert np.array_equal(labels.numpy(), TRUE[d]), "prediction order does not match the table"
    PROB[(exp, d)] = torch.softmax(logits, dim=1).numpy()
    PRED[(exp, d)] = logits.argmax(dim=1).numpy()
    results[(exp, d)] = scores(TRUE[d], PRED[(exp, d)], d, PROB[(exp, d)])
    # Save every prediction with its probabilities (the raw material for Sections 6-9)
    predictions = tables[d][["image_id", "label"]].copy()
    predictions["predicted"] = [CLASS_NAMES[d][i] for i in PRED[(exp, d)]]
    for i, c in enumerate(CLASS_NAMES[d]):
        predictions[f"prob_{c}"] = PROB[(exp, d)][:, i].round(4)
    predictions.to_csv(OUT / f"test_predictions_{exp}_{d}.csv", index=False)
EVAL_SECONDS = time.time() - eval_start
INFER_PEAK_GB = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0.0

# Baseline: always predict the most common training class
baseline = {}
for d in DOMAINS:
    always = np.full(len(TRUE[d]), majority_class[d])
    baseline[d] = scores(TRUE[d], always, d)

rows = []
for d in DOMAINS:
    rows.append({"domain": d, "model": "majority class", **baseline[d]})
    for exp in ["A", "B"]:
        rows.append({"domain": d, "model": exp, **results[(exp, d)],
                     "val_macro_f1": val_score[(exp, d)]["macro_f1"],
                     "gap": results[(exp, d)]["macro_f1"] - val_score[(exp, d)]["macro_f1"]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"\nevaluated {sum(len(t) for t in tables.values()):,} images x 2 models in {EVAL_SECONDS:.0f} s "
      f"| peak GPU memory {INFER_PEAK_GB:.1f} GB")


def pct(x):
    return f"{100 * x:.1f}"


def signed(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(100 * x):.1f}"


def latex_number(value):
    return f"{value:,}".replace(",", "{,}")


latex = ["\\begin{tabular}{llrrrr}", "\\toprule",
         "Domain & Model & Macro-F1 & Bal.\\ acc. & Accuracy & AUC \\\\", "\\midrule"]
for d in DOMAINS:
    a, b, base = results[("A", d)], results[("B", d)], baseline[d]
    latex.append(f"{'Skin' if d == 'skin' else 'Vehicle'} & Majority class & {pct(base['macro_f1'])} "
                 f"& {pct(base['bal_acc'])} & {pct(base['acc'])} & -- \\\\")
    for exp, r in [("A: independent", a), ("B: shared", b)]:
        latex.append(f" & {exp} & {pct(r['macro_f1'])} & {pct(r['bal_acc'])} & {pct(r['acc'])} & {pct(r['auc'])} \\\\")
    latex.append(f" & B $-$ A & {signed(b['macro_f1'] - a['macro_f1'])} & {signed(b['bal_acc'] - a['bal_acc'])} "
                 f"& {signed(b['acc'] - a['acc'])} & {signed(b['auc'] - a['auc'])} \\\\")
    latex.append("\\midrule" if d == "skin" else "\\bottomrule")
latex.append("\\end{tabular}")
(OUT / "tables" / "test_results.tex").write_text("\n".join(latex) + "\n")
print("saved tables/test_results.tex")
""")

# ======================================================================= 6. Confusion + per class
md(r"""
## 6. Confusion matrices and per-class results

**What:** the test confusion matrix for each model and domain, and a per-class table (F1, AUC, number of test images).
**How to read a confusion matrix:** row = true class, column = predicted class, each row as percentages of that class.
The diagonal is "correct". Compare the A and B matrix for the same domain cell by cell: that is where any cost of sharing hides.
""")
code(r"""
DOMAIN_COLOUR = {"skin": "#b5523b", "vehicle": "#3b6fb5"}
EXP_LABEL = {"A": "A: independent", "B": "B: shared"}

fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
CONFUSION = {}
for r, d in enumerate(DOMAINS):
    for c, exp in enumerate(["A", "B"]):
        CONFUSION[(exp, d)] = confusion_matrix(TRUE[d], PRED[(exp, d)], labels=list(range(NUM_CLASSES[d])))
        matrix = np.nan_to_num(confusion_matrix(TRUE[d], PRED[(exp, d)], labels=list(range(NUM_CLASSES[d])),
                                                normalize="true"))
        ax = axes[r, c]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        names = CLASS_NAMES[d]
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{matrix[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > 0.5 else "black")
        ax.set_title(f"{d}, {EXP_LABEL[exp]} (test)")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
fig.tight_layout()
fig.savefig(OUT / "figures" / "confusion_test.pdf"); plt.show()

per_class_rows = []
for d in DOMAINS:
    support = np.bincount(TRUE[d], minlength=NUM_CLASSES[d])
    f1s = {exp: f1_score(TRUE[d], PRED[(exp, d)], average=None, labels=list(range(NUM_CLASSES[d])), zero_division=0)
           for exp in ["A", "B"]}
    recalls = {exp: recall_score(TRUE[d], PRED[(exp, d)], average=None, labels=list(range(NUM_CLASSES[d])), zero_division=0)
               for exp in ["A", "B"]}
    precisions = {exp: precision_score(TRUE[d], PRED[(exp, d)], average=None, labels=list(range(NUM_CLASSES[d])),
                                       zero_division=0) for exp in ["A", "B"]}
    aucs = {exp: auc_per_class(TRUE[d], PROB[(exp, d)], d) for exp in ["A", "B"]}
    for i, name in enumerate(CLASS_NAMES[d]):
        per_class_rows.append({"domain": d, "class": name, "n": int(support[i]),
                               "A_precision": precisions["A"][i], "B_precision": precisions["B"][i],
                               "A_recall": recalls["A"][i], "B_recall": recalls["B"][i],
                               "A_f1": f1s["A"][i], "B_f1": f1s["B"][i],
                               "A_auc": aucs["A"][i], "B_auc": aucs["B"][i]})
per_class = pd.DataFrame(per_class_rows)
print(per_class.round(3).to_string(index=False))

latex = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Domain & Class & $n$ & A F1 & B F1 & A AUC & B AUC \\\\", "\\midrule"]
for d in DOMAINS:
    for _, row in per_class[per_class.domain == d].iterrows():
        prefix = ("Skin" if d == "skin" else "Vehicle") if row["class"] == CLASS_NAMES[d][0] else ""
        latex.append(f"{prefix} & {row['class']} & {row['n']} & {pct(row['A_f1'])} & {pct(row['B_f1'])} "
                     f"& {pct(row['A_auc'])} & {pct(row['B_auc'])} \\\\")
    latex.append("\\midrule" if d == "skin" else "\\bottomrule")
latex.append("\\end{tabular}")
(OUT / "tables" / "per_class_test.tex").write_text("\n".join(latex) + "\n")
print("saved tables/per_class_test.tex")
""")

# ======================================================================= 7. Error analysis
md(r"""
## 7. Error analysis: where the models fail, and whether A and B fail on the same images

**What:** the biggest confusion pairs, the Phase 3 stories re-checked on test (melanoma missed as a mole, vasc false alarms,
Truck read as Car), how often A and B disagree, and example images where one experiment is right and the other wrong.
**Why disagreement matters:** if B were a strictly worse A, B's errors would contain A's. Images that only A gets right —
and images that only B gets right — show the two training regimes genuinely learned different things.
""")
code(r"""
for d in DOMAINS:
    print(f"\n==== {d} ====")
    names = CLASS_NAMES[d]
    for exp in ["A", "B"]:
        cm = CONFUSION[(exp, d)]
        off = [(names[i], names[j], int(cm[i, j]), int(cm[i].sum()))
               for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j] > 0]
        top = sorted(off, key=lambda t: -t[2])[:3]
        print(f"{exp} top confusions: " + " | ".join(f"{t} -> {p}: {k}/{n} ({k / n:.0%})" for t, p, k, n in top))
    a_right = PRED[("A", d)] == TRUE[d]
    b_right = PRED[("B", d)] == TRUE[d]
    print(f"A right & B wrong: {int((a_right & ~b_right).sum())} images | "
          f"B right & A wrong: {int((~a_right & b_right).sum())} images | "
          f"both wrong: {int((~a_right & ~b_right).sum())} of {len(TRUE[d])}")

# The Phase 3 stories, re-checked on the final exam
mel, nv, vasc = (label_maps["skin"][c] for c in ["mel", "nv", "vasc"])
truck, car = label_maps["vehicle"]["Truck"], label_maps["vehicle"]["Car"]
for exp in ["A", "B"]:
    mel_as_nv = int(CONFUSION[(exp, "skin")][mel, nv])
    mel_total = int(CONFUSION[(exp, "skin")][mel].sum())
    vasc_predicted = int(CONFUSION[(exp, "skin")][:, vasc].sum())
    vasc_correct = int(CONFUSION[(exp, "skin")][vasc, vasc])
    truck_as_car = int(CONFUSION[(exp, "vehicle")][truck, car])
    truck_total = int(CONFUSION[(exp, "vehicle")][truck].sum())
    print(f"\n{exp}: melanoma read as mole {mel_as_nv}/{mel_total} | vasc: {vasc_correct} right, "
          f"{vasc_predicted - vasc_correct} false alarms | Truck read as Car {truck_as_car}/{truck_total}")
    NUMBERS[f"melAsNv{exp}"] = f"{mel_as_nv}/{mel_total}"
    NUMBERS[f"vascFalse{exp}"] = vasc_predicted - vasc_correct
    NUMBERS[f"truckAsCar{exp}"] = f"{truck_as_car}/{truck_total}"

# Example images where exactly one experiment is right (up to 4 per domain, highest-confidence first)
fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
for r, d in enumerate(DOMAINS):
    a_right = PRED[("A", d)] == TRUE[d]
    b_right = PRED[("B", d)] == TRUE[d]
    candidates = []
    for mask, tag in [(a_right & ~b_right, "only A right"), (~a_right & b_right, "only B right")]:
        idx = np.flatnonzero(mask)
        order = np.argsort(-PROB[("B" if "A" in tag else "A", d)][idx].max(axis=1))   # the confident mistakes first
        candidates += [(i, tag) for i in idx[order][:2]]
    for c in range(4):
        ax = axes[r, c]
        ax.axis("off")
        if c < len(candidates):
            i, tag = candidates[c]
            ax.imshow(cache[d][i])
            names = CLASS_NAMES[d]
            ax.set_title(f"{tag}\ntrue {names[TRUE[d][i]]} | A: {names[PRED[('A', d)][i]]} | "
                         f"B: {names[PRED[('B', d)][i]]}", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "figures" / "error_examples.pdf"); plt.show()
""")

# ======================================================================= 8. Bootstrap
md(r"""
## 8. Is the gap real? A paired bootstrap

**What:** for each domain, estimate how much the B − A difference would wobble if we had drawn a different test set,
and give a 95% confidence interval for it.
**Concept, the bootstrap:** our test set is one sample from a larger world of possible images. We cannot collect new test sets,
but we can fake it: draw, say, 1,467 skin **lesions** *with replacement* from our 1,467 (some appear twice, some not at all) and
re-score both models on that resample. Repeat 10,000 times and the spread of B − A shows how much the gap depends on which
images happened to land in the test set — like re-running a randomised algorithm 10,000 times to see the spread of outcomes.
**Paired** means A and B are always scored on the *same* resample, so the difference isn't blurred by resampling luck.
We resample whole lesions/groups (the Phase 2 grouping), never single images, because images of one lesion are not independent.
**How to read it:** if the 95% interval contains 0, the test set cannot tell A and B apart at this sample size.
""")
code(r"""
def cm_fast(true, predicted, num_classes):
    # Confusion matrix as counts, via one bincount: rows = true class, columns = predicted class
    return np.bincount(true * num_classes + predicted, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def macro_f1_fast(cm):
    tp = np.diag(cm)
    denominator = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    return float(np.mean(np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator > 0)))


def bal_acc_fast(cm):
    support = cm.sum(axis=1)
    present = support > 0                      # like sklearn: average recall over the classes that appear in the data
    return float(np.mean(np.diag(cm)[present] / support[present]))


# The fast versions must agree with sklearn before we trust them 10,000 times
for d in DOMAINS:
    for exp in ["A", "B"]:
        cm = cm_fast(TRUE[d], PRED[(exp, d)], NUM_CLASSES[d])
        assert abs(macro_f1_fast(cm) - results[(exp, d)]["macro_f1"]) < 1e-12
        assert abs(bal_acc_fast(cm) - results[(exp, d)]["bal_acc"]) < 1e-12
print("fast confusion-matrix metrics agree exactly with sklearn")

rng = np.random.default_rng(SEED)
BOOT = {}
boot_rows = []
start = time.time()
for d in DOMAINS:
    group_indices = list(tables[d].groupby(GROUP_COLUMN[d]).indices.values())   # row numbers of each lesion / group
    n_groups = len(group_indices)
    deltas = {"macro_f1": np.empty(BOOT_N), "bal_acc": np.empty(BOOT_N)}
    for b in range(BOOT_N):
        chosen = rng.integers(0, n_groups, n_groups)                 # n_groups draws WITH replacement
        idx = np.concatenate([group_indices[g] for g in chosen])
        true = TRUE[d][idx]
        cm_a = cm_fast(true, PRED[("A", d)][idx], NUM_CLASSES[d])    # paired: A and B on the SAME resample
        cm_b = cm_fast(true, PRED[("B", d)][idx], NUM_CLASSES[d])
        deltas["macro_f1"][b] = macro_f1_fast(cm_b) - macro_f1_fast(cm_a)
        deltas["bal_acc"][b] = bal_acc_fast(cm_b) - bal_acc_fast(cm_a)
    for metric, values in deltas.items():
        low, high = np.percentile(values, [2.5, 97.5])
        observed = results[("B", d)][metric] - results[("A", d)][metric]
        BOOT[(d, metric)] = {"observed": observed, "mean": float(values.mean()),
                             "low": float(low), "high": float(high),
                             "p_b_ge_a": float((values >= 0).mean())}
        boot_rows += [{"domain": d, "metric": metric, "delta": v} for v in values]
        verdict = "0 is OUTSIDE the interval: a real difference" if low > 0 or high < 0 else \
                  "0 is inside the interval: the test set cannot tell A and B apart"
        print(f"{d:7s} {metric:8s}: B - A = {100 * observed:+.1f} points, 95% CI [{100 * low:+.1f}, {100 * high:+.1f}] "
              f"| P(B >= A) = {BOOT[(d, metric)]['p_b_ge_a']:.0%} | {verdict}")
pd.DataFrame(boot_rows).to_csv(OUT / "bootstrap_deltas.csv", index=False)
print(f"{BOOT_N:,} resamples per domain in {time.time() - start:.0f} s | resampled by "
      f"{GROUP_COLUMN['skin']} (skin) and {GROUP_COLUMN['vehicle']} (vehicle)")
""")

# ======================================================================= 9. Bias check
md(r"""
## 9. Bias and fairness check

**What:** performance split by subgroup. Skin: sex, age band, body site, and `dx_type` (how the ground-truth label was obtained —
`histo` means a biopsy, the others are weaker evidence). The clinically critical number per subgroup is **melanoma recall**:
of the true melanomas in this subgroup, how many did the model catch? Vehicle: image-size bands (the per-class view is Section 6,
and the uploader documented nothing else to split by).
**Why:** a model can look fine on average while failing one group; our Phase 2 bias facts (54% male, median age 50, two clinics)
say the data was never balanced. **The most important check is impossible:** HAM10000 does not record skin tone, and darker skin
is known to be under-represented in dermoscopy datasets, so good subgroup numbers here must not be read as "fair for everyone".
**Caution:** subgroups are small (a few dozen to a few hundred images), so small differences are within noise; we report sizes
with every number.
""")
code(r"""
def subgroup_table(domain, frame, dimension, order=None):
    rows = []
    values = order if order is not None else sorted(frame[dimension].astype(str).unique())
    for value in values:
        idx = frame.index[frame[dimension].astype(str) == str(value)].to_numpy()
        if len(idx) == 0:
            continue
        row = {"dimension": dimension, "subgroup": value, "n": len(idx)}
        for exp in ["A", "B"]:
            true, predicted = TRUE[domain][idx], PRED[(exp, domain)][idx]
            cm = cm_fast(true, predicted, NUM_CLASSES[domain])
            row[f"{exp}_acc"] = accuracy_score(true, predicted)
            row[f"{exp}_bal_acc"] = bal_acc_fast(cm)
            if domain == "skin":
                mel_mask = true == label_maps["skin"]["mel"]
                row[f"{exp}_mel_recall"] = float((predicted[mel_mask] == label_maps["skin"]["mel"]).mean()) \
                    if mel_mask.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---- Skin subgroups ----------------------------------------------------------------------------------
skin = tables["skin"].copy()
skin["sex"] = skin["sex"].fillna("unknown")
AGE_ORDER = ["0-35", "36-55", "56-70", "71+", "unknown"]
skin["age_band"] = pd.cut(skin["age"], bins=[-1, 35, 55, 70, 200], labels=AGE_ORDER[:4]).astype(str)
skin.loc[skin["age"].isna(), "age_band"] = "unknown"
top_sites = skin["localization"].value_counts().head(4).index
skin["site"] = np.where(skin["localization"].isin(top_sites), skin["localization"], "other")

skin_bias = pd.concat([
    subgroup_table("skin", skin, "sex"),
    subgroup_table("skin", skin, "age_band", order=AGE_ORDER),
    subgroup_table("skin", skin, "site"),
    subgroup_table("skin", skin, "dx_type"),
], ignore_index=True)
print("SKIN subgroups (balanced accuracy uses only the classes present in the subgroup)")
print(skin_bias.round(3).to_string(index=False))

# ---- Vehicle subgroups -------------------------------------------------------------------------------
vehicle = tables["vehicle"].copy()
vehicle["shorter_side"] = vehicle[["width", "height"]].min(axis=1)
SIZE_ORDER = ["small", "medium", "large"]
# Terciles by hand (pd.qcut fails when many images share the same size)
third, two_thirds = vehicle["shorter_side"].quantile([1 / 3, 2 / 3])
vehicle["size_band"] = np.where(vehicle["shorter_side"] <= third, "small",
                                np.where(vehicle["shorter_side"] <= two_thirds, "medium", "large"))
for band in SIZE_ORDER:
    pixels = vehicle.loc[vehicle.size_band == band, "shorter_side"]
    print(f"vehicle {band}: shorter side {pixels.min():.0f}-{pixels.max():.0f} px")
vehicle_bias = subgroup_table("vehicle", vehicle, "size_band", order=SIZE_ORDER)
print(vehicle_bias.round(3).to_string(index=False))

skin_bias.to_csv(OUT / "bias_skin.csv", index=False)
vehicle_bias.to_csv(OUT / "bias_vehicle.csv", index=False)


def dash_if_nan(x, as_pct=True):
    return "--" if pd.isna(x) else pct(x)


latex = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         "Dimension & Subgroup & $n$ & A bal.\\ acc. & B bal.\\ acc. & A mel recall & B mel recall \\\\", "\\midrule"]
shown = {"sex": "Sex", "age_band": "Age", "site": "Body site", "dx_type": "Label source"}
previous = None
for _, row in skin_bias.iterrows():
    label = shown[row["dimension"]] if row["dimension"] != previous else ""
    previous = row["dimension"]
    subgroup = str(row["subgroup"]).replace("_", "\\_")      # LaTeX: a bare _ in "follow_up" breaks compilation
    latex.append(f"{label} & {subgroup} & {row['n']} & {pct(row['A_bal_acc'])} & {pct(row['B_bal_acc'])} "
                 f"& {dash_if_nan(row['A_mel_recall'])} & {dash_if_nan(row['B_mel_recall'])} \\\\")
latex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables" / "bias_skin.tex").write_text("\n".join(latex) + "\n")

latex = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Size band & $n$ & A acc. & B acc. & A bal.\\ acc. & B bal.\\ acc. \\\\", "\\midrule"]
for _, row in vehicle_bias.iterrows():
    latex.append(f"{row['subgroup']} & {row['n']} & {pct(row['A_acc'])} & {pct(row['B_acc'])} "
                 f"& {pct(row['A_bal_acc'])} & {pct(row['B_bal_acc'])} \\\\")
latex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables" / "bias_vehicle.tex").write_text("\n".join(latex) + "\n")
print("saved tables/bias_skin.tex and tables/bias_vehicle.tex")

# Overall melanoma recall (the headline safety number for the skin domain)
for exp in ["A", "B"]:
    mel_mask = TRUE["skin"] == label_maps["skin"]["mel"]
    NUMBERS[f"melRecall{exp}"] = float((PRED[(exp, "skin")][mel_mask] == label_maps["skin"]["mel"]).mean())
    print(f"{exp}: melanoma recall overall = {NUMBERS[f'melRecall{exp}']:.1%}")
""")

# ======================================================================= 10. Robustness
md(r"""
## 10. Robustness: the same exam with the pictures degraded

**What:** re-run the test evaluation five more times per model, each time with one defined corruption applied to every image:
a 15° rotation, Gaussian pixel noise (σ = 0.05 and 0.10 on a 0–1 scale), and brightness scaled to 70% and 130%.
We report each condition's macro-F1 and its change against the clean run.
**Why:** real inputs are not as tidy as a curated dataset (a tilted camera, sensor noise, bad lighting). A model that collapses
under mild corruption would be fragile in practice, and we promised this check in our proposal. It also asks whether sharing
(B) makes features more or less brittle than specialisation (A).
**Fair comparison:** every corruption is deterministic (the noise is seeded per image), and A and B see identical corrupted images.
""")
code(r"""
crop = T.CenterCrop(224)
to_float = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)


class PerturbedImages(Dataset):
    # The cached image with one defined corruption, then the normal evaluation pipeline
    def __init__(self, arrays, labels, kind, amount):
        self.arrays = arrays
        self.labels = labels
        self.kind = kind
        self.amount = amount

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = shrink(Image.fromarray(self.arrays[i]))   # a no-op on cached images, but keeps every op identical to Section 3
        if self.kind == "rotation":
            image = image.rotate(self.amount, resample=Image.BILINEAR)     # corners fill with black, as a tilt would
        x = to_float(crop(image))
        if self.kind == "brightness":
            x = (x * self.amount).clamp(0, 1)
        elif self.kind == "noise":
            generator = torch.Generator().manual_seed(SEED * 100_000 + i)  # per-image seed: reproducible, worker-independent
            x = (x + torch.randn(x.shape, generator=generator) * self.amount).clamp(0, 1)
        return normalize(x), self.labels[i]


# With no corruption this pipeline must equal the Section 3 pipeline exactly
for d in DOMAINS:
    plain = PerturbedImages(cache[d], tables[d]["label_idx"].tolist(), kind=None, amount=0)
    for i in range(min(5, len(tables[d]))):
        assert torch.equal(plain[i][0], eval_tf(Image.fromarray(cache[d][i])))
print("corruption pipeline with no corruption = the clean pipeline")

PERTURBATIONS = [("rotation", 15, "rotate 15°"), ("noise", 0.05, "noise σ=0.05"), ("noise", 0.10, "noise σ=0.10"),
                 ("brightness", 0.7, "brightness ×0.7"), ("brightness", 1.3, "brightness ×1.3")]
ROBUST = {}
robust_start = time.time()
for kind, amount, label in PERTURBATIONS:
    for d in DOMAINS:
        loader = make_loader(PerturbedImages(cache[d], tables[d]["label_idx"].tolist(), kind, amount))
        for exp in ["A", "B"]:
            logits, _ = predict(models[(exp, d)], loader, d)
            ROBUST[(exp, d, label)] = float(f1_score(TRUE[d], logits.argmax(dim=1).numpy(), average="macro",
                                                     labels=list(range(NUM_CLASSES[d])), zero_division=0))
ROBUST_SECONDS = time.time() - robust_start
print(f"20 corrupted evaluations in {ROBUST_SECONDS / 60:.1f} min")

rows = []
for kind, amount, label in [(None, 0, "clean")] + PERTURBATIONS:
    row = {"condition": label}
    for d in DOMAINS:
        for exp in ["A", "B"]:
            clean = results[(exp, d)]["macro_f1"]
            value = clean if label == "clean" else ROBUST[(exp, d, label)]
            row[f"{d}_{exp}"] = value
            row[f"{d}_{exp}_drop"] = value - clean
    rows.append(row)
robust_table = pd.DataFrame(rows)
print(robust_table.round(3).to_string(index=False))
robust_table.to_csv(OUT / "robustness.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
conditions = [r["condition"] for r in rows]
x = np.arange(len(conditions))
for ax, d in zip(axes, DOMAINS):
    ax.bar(x - 0.19, [100 * r[f"{d}_A"] for r in rows], width=0.38, color="#8a8a8a", label="A: independent")
    ax.bar(x + 0.19, [100 * r[f"{d}_B"] for r in rows], width=0.38, color=DOMAIN_COLOUR[d], label="B: shared")
    ax.set_xticks(x, conditions, rotation=20, ha="right")
    ax.set_ylabel("test macro-F1 (%)")
    ax.set_title(f"{d}: robustness to corruption")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "figures" / "robustness.pdf"); plt.show()

LATEX_CONDITION = {"rotate 15°": "rotation $15^{\\circ}$", "noise σ=0.05": "noise $\\sigma{=}0.05$",
                   "noise σ=0.10": "noise $\\sigma{=}0.10$", "brightness ×0.7": "brightness $\\times\\,0.7$",
                   "brightness ×1.3": "brightness $\\times\\,1.3$"}
latex = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "Condition & Skin A & Skin B & Vehicle A & Vehicle B \\\\", "\\midrule"]
for r in rows:
    if r["condition"] == "clean":
        latex.append(f"clean & {pct(r['skin_A'])} & {pct(r['skin_B'])} & {pct(r['vehicle_A'])} & {pct(r['vehicle_B'])} \\\\")
        latex.append("\\midrule")
    else:
        latex.append(f"{LATEX_CONDITION[r['condition']]} & {signed(r['skin_A_drop'])} & {signed(r['skin_B_drop'])} "
                     f"& {signed(r['vehicle_A_drop'])} & {signed(r['vehicle_B_drop'])} \\\\")
latex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables" / "robustness.tex").write_text("\n".join(latex) + "\n")
print("saved tables/robustness.tex (clean row = macro-F1, other rows = change vs clean)")
""")

# ======================================================================= 11. Cost
md(r"""
## 11. Computational cost (hypothesis H3)

**What:** what each experiment costs — weights to store, minutes to train (from Phase 3's log), and inference speed measured
here under identical conditions: median latency for a single image, and throughput at batch 64.
**Concept, latency vs throughput:** latency is how long one image takes (matters for an interactive tool); throughput is how
many images per second a full batch sustains (matters for bulk processing). B's trunk does the same per-image work as one of
A's models, so speed should be similar — **B's saving is memory**: serving *both* domains needs two full ResNet50s under A but
only one trunk (plus two tiny stems and heads) under B.
""")
code(r"""
def latency_ms(model, domain, batch_size):
    reps, warmup = (200, 20) if DEVICE.type == "cuda" else (5, 1)
    x = torch.randn(batch_size, 3, 224, 224, device=DEVICE).to(memory_format=torch.channels_last)
    times = []
    with torch.no_grad():
        for i in range(warmup + reps):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            with autocast():
                model(x, domain) if isinstance(model, SharedResNet) else model(x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


latency, throughput = {}, {}
for exp in ["A", "B"]:
    latency[exp] = float(np.mean([latency_ms(models[(exp, d)], d, 1) for d in DOMAINS]))
    throughput[exp] = float(np.mean([64 / latency_ms(models[(exp, d)], d, 64) * 1000 for d in DOMAINS]))

train_minutes = {exp: d3_history[(d3_history.experiment == exp) & (d3_history.domain == "skin")].epoch_seconds.sum() / 60
                 for exp in ["A", "B"]}
train_peak_gb = {exp: d3_history[d3_history.experiment == exp].peak_gb.max() for exp in ["A", "B"]}
weights_mb = {"A": params_A * 4 / 1e6, "B": params_B * 4 / 1e6}   # float32: 4 bytes per weight

cost = pd.DataFrame({
    "A: independent": [f"{params_A:,}", f"{weights_mb['A']:.0f}", f"{train_minutes['A']:.1f}", f"{train_peak_gb['A']:.1f}",
                       f"{latency['A']:.1f}", f"{throughput['A']:.0f}"],
    "B: shared": [f"{params_B:,}", f"{weights_mb['B']:.0f}", f"{train_minutes['B']:.1f}", f"{train_peak_gb['B']:.1f}",
                  f"{latency['B']:.1f}", f"{throughput['B']:.0f}"],
}, index=["parameters (both domains)", "weights (MB, float32)", "training time (min, Phase 3)",
          "peak training memory (GB, Phase 3)", "latency (ms, batch 1, median)", "throughput (images/s, batch 64)"])
print(cost.to_string())

latex = ["\\begin{tabular}{lrr}", "\\toprule", "Cost & A: independent & B: shared \\\\", "\\midrule"]
for index, row in cost.iterrows():
    a_value = row['A: independent'].replace(",", "{,}")
    b_value = row['B: shared'].replace(",", "{,}")
    latex.append(f"{index} & {a_value} & {b_value} \\\\")
latex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables" / "cost.tex").write_text("\n".join(latex) + "\n")
print("saved tables/cost.tex")
""")

# ======================================================================= 12. Verdict
md(r"""
## 12. Verdict on the hypotheses

**What:** the three hypotheses from our proposal, answered from the numbers above (printed; the report gives the discussion).
- **H1 — sharing is at least as good:** read the Section 8 confidence intervals. If 0 is inside, A and B are statistically
  indistinguishable on this test set, which *supports* H1's "at least as good" at half the parameters; if B − A is clearly
  negative, H1 is rejected for that domain.
- **H2 — the benefit shrinks with heterogeneity:** one domain pair cannot show a trend; discussion only, as planned.
- **H3 — benefit vs cost:** Section 11. B's case rests on memory, not speed.
""")
code(r"""
print("H1 (B >= A), per domain and metric:")
for (d, metric), b in BOOT.items():
    if b["low"] > 0:
        verdict = "B is significantly BETTER"
    elif b["high"] < 0:
        verdict = "B is significantly WORSE: H1 rejected here"
    else:
        verdict = "no significant difference: consistent with H1 at half the parameters"
    print(f"  {d:7s} {metric:8s}: B-A = {100 * b['observed']:+.1f} [{100 * b['low']:+.1f}, {100 * b['high']:+.1f}] -> {verdict}")
print(f"\nH3: B stores {pct(1 - params_B / params_A)}% fewer weights ({weights_mb['B']:.0f} vs {weights_mb['A']:.0f} MB) "
      f"at a latency of {latency['B']:.1f} vs {latency['A']:.1f} ms per image.")
print("H2: discussion only (one domain pair cannot show a trend).")
""")

# ======================================================================= 13. Exports
md(r"""
## 13. Exports for the report

**What:** every number the report quotes (`numbers_phase4.tex`), the same numbers as JSON, and one zip with all tables,
figures and prediction files. As in every phase, the report reads generated numbers, so it can never disagree with this notebook.
""")
code(r"""
report_numbers = {}
TOKEN = {"skin": "Skin", "vehicle": "Veh"}
for d in DOMAINS:
    t = TOKEN[d]
    for key, name in [("macro_f1", "MacroF"), ("bal_acc", "BalAcc"), ("acc", "Acc")]:
        report_numbers[f"tstBase{t}{name}"] = pct(baseline[d][key])
    for exp in ["A", "B"]:
        for key, name in [("macro_f1", "MacroF"), ("bal_acc", "BalAcc"), ("acc", "Acc"), ("auc", "Auc")]:
            report_numbers[f"tst{exp}{t}{name}"] = pct(results[(exp, d)][key])
        report_numbers[f"gap{exp}{t}MacroF"] = signed(results[(exp, d)]["macro_f1"] - val_score[(exp, d)]["macro_f1"])
    for key, name in [("macro_f1", "MacroF"), ("bal_acc", "BalAcc"), ("acc", "Acc"), ("auc", "Auc")]:
        report_numbers[f"tstD{t}{name}"] = signed(results[("B", d)][key] - results[("A", d)][key])
    for metric, name in [("macro_f1", "MacroF"), ("bal_acc", "BalAcc")]:
        b = BOOT[(d, metric)]
        report_numbers[f"boot{t}{name}Mean"] = signed(b["mean"])
        report_numbers[f"boot{t}{name}Lo"] = signed(b["low"])
        report_numbers[f"boot{t}{name}Hi"] = signed(b["high"])
    report_numbers[f"bootProbBgeA{t}"] = pct(BOOT[(d, "macro_f1")]["p_b_ge_a"])

CONDITION_NAME = {"rotate 15°": "Rot", "noise σ=0.05": "NoiseLo", "noise σ=0.10": "NoiseHi",
                  "brightness ×0.7": "BrightLo", "brightness ×1.3": "BrightHi"}
for (exp, d, label), value in ROBUST.items():
    report_numbers[f"rob{exp}{TOKEN[d]}{CONDITION_NAME[label]}Delta"] = signed(value - results[(exp, d)]["macro_f1"])

report_numbers.update({
    "tstSkinN": latex_number(len(tables["skin"])), "tstVehN": latex_number(len(tables["vehicle"])),
    "bootN": latex_number(BOOT_N),
    "melRecallA": pct(NUMBERS["melRecallA"]), "melRecallB": pct(NUMBERS["melRecallB"]),
    "melAsNvA": NUMBERS["melAsNvA"], "melAsNvB": NUMBERS["melAsNvB"],
    "vascFalseA": NUMBERS["vascFalseA"], "vascFalseB": NUMBERS["vascFalseB"],
    "truckAsCarA": NUMBERS["truckAsCarA"], "truckAsCarB": NUMBERS["truckAsCarB"],
    "latAms": f"{latency['A']:.1f}", "latBms": f"{latency['B']:.1f}",
    "thrA": f"{throughput['A']:.0f}", "thrB": f"{throughput['B']:.0f}",
    "weightsMbA": f"{weights_mb['A']:.0f}", "weightsMbB": f"{weights_mb['B']:.0f}",
    "trainMinAagain": f"{train_minutes['A']:.1f}", "trainMinBagain": f"{train_minutes['B']:.1f}",
    "infPeakGb": f"{INFER_PEAK_GB:.1f}",
    "runMinutes": f"{(time.time() - NOTEBOOK_START) / 60:.0f}",
    "gpuNameAgain": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
})
lines = ["% Generated by the Phase 4 notebook. Do not edit by hand: rerun the notebook instead."]
lines += ["\\newcommand{\\" + name + "}{" + str(value) + "}" for name, value in report_numbers.items()]
(OUT / "numbers_phase4.tex").write_text("\n".join(lines) + "\n")
with open(OUT / "numbers_phase4.json", "w") as f:
    json.dump({k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in report_numbers.items()}, f, indent=1)

if QUICK:   # project the real run from this rehearsal (image-count-proportional parts scale up; bootstrap is size-bound)
    full = {"skin": 1467, "vehicle": 2090}
    scale = sum(full.values()) / sum(len(t) for t in tables.values())
    projected = (CACHE_SECONDS + EVAL_SECONDS + ROBUST_SECONDS) * scale / 60 + 3
    print(f"projected real run: about {projected:.0f} minutes")

final_zip = OUT / "F26-8_phase4_outputs.zip"
final_zip.unlink(missing_ok=True)
with zipfile.ZipFile(final_zip, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        relative = path.relative_to(OUT)
        skip = path.suffix in {".tmp", ".zip"} or any(p.startswith(".") or p == "quick" for p in relative.parts)
        if path.is_file() and not skip:
            archive.write(path, relative)
print(f"{final_zip.name}: {final_zip.stat().st_size / 1e6:.1f} MB")
print("files written:")
for path in sorted(OUT.rglob("*")):
    if path.is_file() and not any(p.startswith(".") for p in path.relative_to(OUT).parts):
        print(f"  {path.relative_to(OUT)}  ({path.stat().st_size / 1e6:.2f} MB)")
print(f"\ntotal notebook time: {(time.time() - NOTEBOOK_START) / 60:.1f} min")
""")

md(r"""
## Summary

- **One-time test evaluation:** the Phase 2 test split, untouched until this committed run, scored the chosen A and B
  checkpoints in both domains: macro-F1, balanced accuracy, accuracy, one-vs-rest AUC, confusion matrices.
- **Honest statistics:** a paired bootstrap (resampled by lesion / vehicle group) says whether the B − A gap is real or noise.
- **Error analysis:** confusion pairs, A/B disagreements, and example images where only one experiment is right.
- **Bias check:** skin performance by sex, age, body site and label source (with melanoma recall per subgroup), vehicle by
  image size — and the honest limit that skin tone was never recorded.
- **Robustness:** macro-F1 under rotation, noise and brightness corruptions, identical for A and B.
- **Cost (H3):** parameters, weight memory, Phase 3 training time, and measured latency/throughput.
- The report (`F26-8.pdf`) reads every number from `numbers_phase4.tex`, generated above.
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
