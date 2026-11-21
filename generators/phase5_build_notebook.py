"""Builds phase5/F26-8.ipynb (Phase 5: Output — results, error analysis, theoretical insights, reproducibility).
Run: python build_notebook.py"""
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
# F26-8 · Phase 5: Results, Error Analysis, Theoretical Insights and Reproducibility

**AI2002 Artificial Intelligence, Fall 2026 · Group 8 (BSE-5A) · Track B: Research & Development**

**Research question:** does sharing one ResNet50 between skin-lesion and vehicle images (hard parameter sharing, Lee et al. 2018)
improve, keep or reduce each domain's performance, compared with two independent ResNet50s?

**Where we stand.** Phase 3 trained both experiments; Phase 4 gave the chosen checkpoints their one-time test exam.
The answer was split: on **vehicles** sharing costs nothing measurable (B − A = −0.8 macro-F1, 95% CI [−1.8, +0.2]) at half the
parameters; on **skin** it costs a real −7.3 (CI [−11.6, −3.1]).
**This notebook asks *why*, and proves our numbers can be reproduced.** It trains nothing and **no model sees a test image again**.

| Part | Sections | Uses | Touches test images? |
| --- | --- | --- | --- |
| **I. Reproducibility audit** | 3, 9 | stored prediction files; reloaded checkpoints on validation | no (re-reads Phase 4's stored predictions) |
| **II. Where the skin gap comes from** | 4–7 | stored prediction files, Phase 3's training log | no |
| **III. Why: two measured mechanisms** | 8–11 | reloaded checkpoints, **validation** images, ImageNet weights | no |

**How to run on Kaggle**
1. **Add Input:** `kmader/skin-cancer-mnist-ham10000`, `iamsandeepprasad/vehicle-data-set`, our Phase 2 outputs
   (`saadmehmood56/f26-8-phase-2-outputs`), **the Phase 3 notebook's output** (checkpoints, training log, validation predictions)
   **and the Phase 4 notebook's output** (test predictions, bootstrap, report numbers). For both notebook outputs:
   Add Input → Your Work → the notebook → the version that did the real run.
2. **Settings:** Accelerator **GPU T4 x2**, **Internet On** (Section 11 downloads the original ImageNet weights to measure how far
   training moved away from them).
3. **Dry run:** `QUICK = True`, Run All (a few minutes; the image sections use a small validation sample).
4. **Real run:** `QUICK = False`, then **Save Version → Save & Run All**.

**Ground rules.** (1) The test set was used once, in Phase 4; here we only *re-read* the predictions Phase 4 stored, and nothing
we compute from them changes any model or any choice. (2) Every mechanism is tested with a **prediction written down before the
measurement**, and the notebook prints whether the measurement agreed. A prediction that fails is reported, not hidden.
Every code cell has a short note above it: **What** it does, **Why** we need it, and the **Concept** behind it.
""")

# ======================================================================= 1. Setup
md(r"""
## 1. Setup

**What:** libraries, every setting in one place, and finding the five inputs by name.
**Why:** as in every phase: one settings block, and no hard-coded Kaggle paths (mount folders change between notebooks).
""")
code(r"""
import copy, json, math, time, random, zipfile, warnings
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
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

warnings.filterwarnings("ignore", category=UserWarning)   # hide harmless library notices
NOTEBOOK_START = time.time()

QUICK = False        # True = dry run on a small validation sample; False = the real run
QUICK_N = 150        # validation images per domain in the dry run
SEED = 42            # same seed as Phases 2-4
BOOT_N = 10_000      # same as Phase 4, so its bootstrap can be reproduced draw for draw
EVAL_BATCH = 128
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"      # same mixed precision as Phases 3 and 4
NUM_WORKERS = 2 if DEVICE.type == "cuda" else 0

INPUT_ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working") / ("quick" if QUICK else "")
for folder in [OUT / "figures", OUT / "tables"]:
    folder.mkdir(parents=True, exist_ok=True)


def find_first(name, want_folder=False):
    # Search all inputs for this file or folder name, skipping dry-run leftovers
    for path in sorted(INPUT_ROOT.rglob(name)):
        if path.is_dir() == want_folder and "quick" not in path.parts:
            return path
    raise FileNotFoundError(f"Could not find '{name}'. Did you add all five inputs?")


HAM_ROOT = find_first("HAM10000_metadata.csv").parent      # skin images
VEH_ROOT = find_first("cardataset", want_folder=True)      # vehicle images
SPLITS = find_first("label_maps.json").parent              # Phase 2: split tables, label maps, class weights
CKPT_SRC = find_first("B_best.pt").parent                  # Phase 3: checkpoints
D3_OUT = CKPT_SRC.parent                                   # Phase 3: training log, validation predictions
D4_OUT = find_first("numbers_phase4.json").parent          # Phase 4: test predictions, bootstrap, numbers

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})

print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
for name, path in [("skin data", HAM_ROOT), ("vehicle data", VEH_ROOT), ("Phase 2", SPLITS), ("Phase 3", D3_OUT),
                   ("Phase 4", D4_OUT)]:
    print(f"{name:13s}: {path}")
if QUICK:
    print("\n*** QUICK DRY RUN ***")
NUMBERS = {}      # every number the report quotes; Section 13 writes them to numbers_phase5.tex
AUDIT = []        # one row per reproduced quantity
""")

# ======================================================================= 2. Stored outputs
md(r"""
## 2. Load what Phases 2–4 stored

**What:** the split tables (for labels and lesion/vehicle groups), the class weights, Phase 3's training log and validation
predictions, and Phase 4's test predictions, bootstrap draws and report numbers.
**Why the order checks:** every prediction file must list exactly the images of its split table, in the same order; otherwise a
"recomputed" score would pair predictions with the wrong labels.
**Concept, re-reading is not re-testing:** the one-use rule forbids letting test results *steer* anything (an epoch, a threshold,
a model). Re-reading stored test predictions to describe *where* errors fall steers nothing: no model is changed, no choice is
made, and every number below would be the same whether we looked or not.
""")
code(r"""
label_maps = json.loads((SPLITS / "label_maps.json").read_text())
class_weights = json.loads((SPLITS / "class_weights.json").read_text())
DOMAINS = ["skin", "vehicle"]
EXPS = ["A", "B"]
SPLITS_USED = ["val", "test"]
CSV_NAME = {"skin": "ham10000", "vehicle": "vehicle"}
GROUP_COLUMN = {"skin": "lesion_id", "vehicle": "group_id"}
CLASS_NAMES = {d: sorted(label_maps[d], key=label_maps[d].get) for d in DOMAINS}   # in label-number order
K = {d: len(CLASS_NAMES[d]) for d in DOMAINS}
STORED_IN = {"val": D3_OUT, "test": D4_OUT}

d3_history = pd.read_csv(D3_OUT / "history.csv")
d3_config = json.loads((D3_OUT / "run_config.json").read_text())
assert not d3_config["quick"], "the attached Phase 3 output is a QUICK dry run, not the real training run"
d4_numbers = json.loads((D4_OUT / "numbers_phase4.json").read_text())
d4_boot = pd.read_csv(D4_OUT / "bootstrap_deltas.csv")
BATCH = d3_config["batch"]                                 # images per training step: 46 skin + 64 vehicle

split_tables, STORED = {}, {}
for split in SPLITS_USED:
    for d in DOMAINS:
        table = pd.read_csv(SPLITS / f"{CSV_NAME[d]}_{split}.csv")
        split_tables[(split, d)] = table
        for exp in EXPS:
            stored = pd.read_csv(STORED_IN[split] / f"{split}_predictions_{exp}_{d}.csv")
            assert stored["image_id"].tolist() == table["image_id"].tolist(), f"{split} {exp} {d}: rows out of order"
            assert (stored["label"] == table["label"]).all()
            STORED[(split, exp, d)] = {
                "true": table["label_idx"].to_numpy(),
                "pred": stored["predicted"].map(label_maps[d]).to_numpy(),
                "prob": stored[[f"prob_{c}" for c in CLASS_NAMES[d]]].to_numpy(),
            }
        print(f"{split:4s} {d:7s}: {len(table):,} images, predictions of A and B aligned with the split table")

chosen_epoch = {}
for d in DOMAINS:
    h = d3_history[(d3_history.experiment == "A") & (d3_history.domain == d)]
    chosen_epoch[("A", d)] = int(h.loc[h.macro_f1.idxmax(), "epoch"])
B_mean = d3_history[d3_history.experiment == "B"].groupby("epoch")["macro_f1"].mean()
for d in DOMAINS:
    chosen_epoch[("B", d)] = int(B_mean.idxmax())
print("chosen epochs (from Phase 3's log):", {f"{e}-{d}": ep for (e, d), ep in chosen_epoch.items()})
""")

# ======================================================================= 3. Audit A
md(r"""
## 3. Reproducibility audit, part 1: recompute every headline number from the stored files

**What:** from the stored prediction files alone, recompute (a) Phase 3's validation scores at the chosen epochs, (b) Phase 4's
test scores and error counts, and (c) **all 40,000 of Phase 4's bootstrap draws**, using the same seed and the same lesion grouping.
Every recomputed value is compared with what the earlier phase reported.
**Why:** "reproducible" should be a measurement, not a promise. If a number in our Phase 4 report could not be regenerated from
its stored inputs, everything built on it would be in doubt.
**Concept, why the bootstrap can be reproduced exactly:** a random-number generator with a fixed seed is a deterministic
sequence. Same seed + same lesion order + same number of draws = the very same 10,000 resamples, down to the last digit.
Along the way we keep each resample's **per-class** F1 and recall, which Section 5 reuses.
""")
code(r"""
def pct(x):
    return f"{100 * x:.1f}"


def signed(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(100 * x):.1f}"


def latex_number(value):
    return f"{value:,}".replace(",", "{,}")


def auc_per_class(true, probs, num_classes):
    # One-vs-rest AUC per class, as in Phase 4
    out = []
    for i in range(num_classes):
        is_class = (true == i).astype(int)
        out.append(roc_auc_score(is_class, probs[:, i]) if 0 < is_class.sum() < len(is_class) else np.nan)
    return np.array(out)


def headline(stored, d):
    true, pred = stored["true"], stored["pred"]
    labels = list(range(K[d]))
    return {"macro_f1": f1_score(true, pred, average="macro", labels=labels, zero_division=0),
            "bal_acc": balanced_accuracy_score(true, pred), "acc": accuracy_score(true, pred),
            "auc": float(np.nanmean(auc_per_class(true, stored["prob"], K[d])))}


def audit(item, reported, recomputed, tolerance, shown=None):
    difference = abs(float(reported) - float(recomputed))
    AUDIT.append({"item": item, "reported": reported, "recomputed": shown if shown is not None else recomputed,
                  "difference": difference, "tolerance": tolerance, "match": difference <= tolerance})


SCORES = {(s, e, d): headline(STORED[(s, e, d)], d) for s in SPLITS_USED for e in EXPS for d in DOMAINS}
TOKEN = {"skin": "Skin", "vehicle": "Veh"}
NAME = {"macro_f1": "MacroF", "bal_acc": "BalAcc", "acc": "Acc", "auc": "Auc"}

# (a) Phase 3 validation scores at the chosen epochs
for exp in EXPS:
    for d in DOMAINS:
        logged = d3_history[(d3_history.experiment == exp) & (d3_history.domain == d)
                            & (d3_history.epoch == chosen_epoch[(exp, d)])].iloc[0]
        for metric in ["macro_f1", "bal_acc", "acc"]:
            audit(f"Phase 3 val {metric} {exp} {d}", logged[metric], SCORES[("val", exp, d)][metric], 1e-3)

# (b) Phase 4 test scores, as printed in its report (one decimal of a percentage)
for exp in EXPS:
    for d in DOMAINS:
        for metric, name in NAME.items():
            reported = float(d4_numbers[f"tst{exp}{TOKEN[d]}{name}"]) / 100
            recomputed = SCORES[("test", exp, d)][metric]
            # Exact, except AUC: Phase 4 stored probabilities rounded to 4 decimals, so AUC may move by 0.1 points
            audit(f"Phase 4 test {metric} {exp} {d}", reported, round(recomputed, 3), 1e-3 + 1e-9 if metric == "auc" else 1e-9,
                  shown=pct(recomputed))

mel, nv, vasc = (label_maps["skin"][c] for c in ["mel", "nv", "vasc"])
truck, car = label_maps["vehicle"]["Truck"], label_maps["vehicle"]["Car"]
for exp in EXPS:
    s, v = STORED[("test", exp, "skin")], STORED[("test", exp, "vehicle")]
    counts = {"melAsNv": f"{int(((s['true'] == mel) & (s['pred'] == nv)).sum())}/{int((s['true'] == mel).sum())}",
              "vascFalse": int(((s["true"] != vasc) & (s["pred"] == vasc)).sum()),
              "truckAsCar": f"{int(((v['true'] == truck) & (v['pred'] == car)).sum())}/{int((v['true'] == truck).sum())}",
              "melRecall": pct(((s["true"] == mel) & (s["pred"] == mel)).sum() / (s["true"] == mel).sum())}
    for key, value in counts.items():
        same = str(value) == str(d4_numbers[f"{key}{exp}"])
        AUDIT.append({"item": f"Phase 4 count {key} {exp}", "reported": d4_numbers[f"{key}{exp}"], "recomputed": value,
                      "difference": 0.0 if same else 1.0, "tolerance": 0.0, "match": same})


# (c) Phase 4's bootstrap, draw for draw
def cm_fast(true, predicted, num_classes):
    return np.bincount(true * num_classes + predicted, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def per_class_f1(cm):
    tp = np.diag(cm)
    denominator = 2 * tp + (cm.sum(axis=0) - tp) + (cm.sum(axis=1) - tp)
    return np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator > 0)


def per_class_recall(cm):
    support = cm.sum(axis=1)
    return np.divide(np.diag(cm), support, out=np.full(len(support), np.nan), where=support > 0)


rng = np.random.default_rng(SEED)            # Phase 4's generator, re-created
BOOT_F1, BOOT_REC = {}, {}
start = time.time()
for d in DOMAINS:                            # same domain order as Phase 4, so the draws line up
    test = STORED[("test", "A", d)]["true"]
    group_indices = list(split_tables[("test", d)].groupby(GROUP_COLUMN[d]).indices.values())
    n_groups = len(group_indices)
    for exp in EXPS:
        BOOT_F1[(exp, d)] = np.empty((BOOT_N, K[d]))
        BOOT_REC[(exp, d)] = np.empty((BOOT_N, K[d]))
    for b in range(BOOT_N):
        chosen = rng.integers(0, n_groups, n_groups)
        idx = np.concatenate([group_indices[g] for g in chosen])
        for exp in EXPS:
            cm = cm_fast(test[idx], STORED[("test", exp, d)]["pred"][idx], K[d])
            BOOT_F1[(exp, d)][b] = per_class_f1(cm)
            BOOT_REC[(exp, d)][b] = per_class_recall(cm)
    for metric in ["macro_f1", "bal_acc"]:
        if metric == "macro_f1":
            delta = BOOT_F1[("B", d)].mean(axis=1) - BOOT_F1[("A", d)].mean(axis=1)
        else:
            delta = np.nanmean(BOOT_REC[("B", d)], axis=1) - np.nanmean(BOOT_REC[("A", d)], axis=1)
        stored_delta = d4_boot[(d4_boot.domain == d) & (d4_boot.metric == metric)]["delta"].to_numpy()
        audit(f"Phase 4 bootstrap: all {BOOT_N:,} {d} {metric} draws (max difference)", 0.0,
              float(np.max(np.abs(delta - stored_delta))), 1e-9)
        low, high = np.percentile(delta, [2.5, 97.5])
        for value, key in [(low, "Lo"), (high, "Hi")]:
            reported = float(d4_numbers[f"boot{TOKEN[d]}{NAME[metric]}{key}"].replace("$+$", "").replace("$-$", "-")) / 100
            audit(f"Phase 4 bootstrap 95% CI {key.lower()} {d} {metric}", reported, round(value, 3), 1e-9, shown=signed(value))
print(f"bootstrap re-run: {BOOT_N:,} resamples per domain in {time.time() - start:.0f} s")

audit_table = pd.DataFrame(AUDIT)
pd.set_option("display.width", 200)
print(audit_table.to_string(index=False))
assert audit_table["match"].all(), "a stored number could not be reproduced (see the rows with match = False)"
print(f"\nAUDIT PART 1 PASSED: all {len(audit_table)} reported quantities reproduced from the stored files")
""")

# ======================================================================= 4. Gap decomposition
md(r"""
## 4. Where does the skin gap come from? An exact per-class decomposition

**What:** split the B − A gap into one contribution per class, on validation and on test.
**Concept, why this split is exact (no approximation):** macro-F1 is the plain average of the per-class F1 scores, so
$\Delta\text{macro-F1} = \frac{1}{K}\sum_c \Delta F1_c$: each class contributes its own change divided by the number of classes.
The same holds for balanced accuracy with per-class recall. So a class with 15 test images weighs exactly as much as one
with 971 — which is the point of macro averaging (rare diseases matter), and also its fragility (a handful of images can move it).
**Also shown:** per-class AUC, which judges the model's *ranking* of images rather than its final answers. If B's AUC stays close
to A's while its F1 drops, B still orders images almost as well, and what failed is *where it draws the line* between classes.
""")
code(r"""
decomp_rows = []
for split in SPLITS_USED:
    for d in DOMAINS:
        labels = list(range(K[d]))
        f1, rec, prec, auc = {}, {}, {}, {}
        for e in EXPS:
            s = STORED[(split, e, d)]
            f1[e] = f1_score(s["true"], s["pred"], average=None, labels=labels, zero_division=0)
            rec[e] = recall_score(s["true"], s["pred"], average=None, labels=labels, zero_division=0)
            prec[e] = precision_score(s["true"], s["pred"], average=None, labels=labels, zero_division=0)
            auc[e] = auc_per_class(s["true"], s["prob"], K[d])
        true = STORED[(split, "A", d)]["true"]
        for i, c in enumerate(CLASS_NAMES[d]):
            decomp_rows.append({"split": split, "domain": d, "class": c, "n": int((true == i).sum()),
                                "weight": class_weights[d][c],
                                "A_f1": f1["A"][i], "B_f1": f1["B"][i], "contrib_f1": (f1["B"][i] - f1["A"][i]) / K[d],
                                "A_recall": rec["A"][i], "B_recall": rec["B"][i], "contrib_bal": (rec["B"][i] - rec["A"][i]) / K[d],
                                "A_precision": prec["A"][i], "B_precision": prec["B"][i],
                                "A_auc": auc["A"][i], "B_auc": auc["B"][i]})
decomp = pd.DataFrame(decomp_rows)
print(decomp.round(3).to_string(index=False))

for split in SPLITS_USED:
    for d in DOMAINS:
        part = decomp[(decomp.split == split) & (decomp.domain == d)]
        total = part["contrib_f1"].sum()
        assert abs(total - (SCORES[(split, "B", d)]["macro_f1"] - SCORES[(split, "A", d)]["macro_f1"])) < 1e-12   # exact
        print(f"{split:4s} {d:7s}: B - A macro-F1 = {100 * total:+.2f} = sum of the per-class contributions | "
              f"classes where B is worse: {int((part.B_f1 < part.A_f1).sum())} of {len(part)}")

skin_test = decomp[(decomp.split == "test") & (decomp.domain == "skin")].set_index("class")
gap = skin_test["contrib_f1"].sum()
NUMBERS.update(
    dfContrib=signed(skin_test.loc["df", "contrib_f1"]),
    dfShare=f"{100 * skin_test.loc['df', 'contrib_f1'] / gap:.0f}",
    dfN=int(skin_test.loc["df", "n"]),
    dfFoneA=pct(skin_test.loc["df", "A_f1"]), dfFoneB=pct(skin_test.loc["df", "B_f1"]),
    restContrib=signed(gap - skin_test.loc["df", "contrib_f1"]),
    skinWorseClassesTest=int((skin_test.B_f1 < skin_test.A_f1).sum()),
    skinAucDropMax=f"{100 * (skin_test.A_auc - skin_test.B_auc).max():.1f}",
    dfAucA=pct(skin_test.loc["df", "A_auc"]), dfAucB=pct(skin_test.loc["df", "B_auc"]),
    dfPrecA=f"{100 * skin_test.loc['df', 'A_precision']:.0f}", dfPrecB=f"{100 * skin_test.loc['df', 'B_precision']:.0f}",
)

# Figure: per-class contributions to B - A macro-F1 (bars = test, dots = validation)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [7, 4]})
for ax, d in zip(axes, DOMAINS):
    t = decomp[(decomp.split == "test") & (decomp.domain == d)]
    v = decomp[(decomp.split == "val") & (decomp.domain == d)]
    y = np.arange(len(t))
    ax.barh(y, 100 * t["contrib_f1"], color="#b5523b" if d == "skin" else "#3b6fb5", label="test")
    ax.scatter(100 * v["contrib_f1"], y, color="black", s=14, zorder=3, label="validation")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(y, [f"{c} ({n})" for c, n in zip(t["class"], t["n"])])
    ax.invert_yaxis()
    ax.set_xlabel("contribution to B − A macro-F1 (points)")
    total_t = f"{100 * t['contrib_f1'].sum():+.1f}".replace("-", "−")
    total_v = f"{100 * v['contrib_f1'].sum():+.1f}".replace("-", "−")
    ax.set_title(f"{d} (test images per class): total test {total_t}, validation {total_v}", fontsize=8.5)
    ax.legend(fontsize=7, loc="lower left" if d == "skin" else "upper left")
fig.tight_layout()
fig.savefig(OUT / "figures" / "gap_decomposition.pdf"); plt.show()
""")

# ======================================================================= 5. Sensitivity
md(r"""
## 5. Does the verdict hinge on one tiny class? Leave-one-class-out bootstrap

**What:** Section 4 shows one class (dermatofibroma, 15 test images) carries a large share of the skin gap. A fair examiner asks:
*is "sharing hurts skin" just a statement about 15 images?* We answer by re-scoring macro-F1 **without each class in turn**, on the
very same 10,000 lesion resamples as Phase 4 (kept in Section 3), and re-computing the 95% interval each time.
**Why all classes, not just df:** dropping only the class that hurts most, after seeing it hurt, would be cherry-picking. We report
every leave-one-out version (and the obvious pair, the two smallest classes df + vasc), whatever they show.
**How to read it:** if the interval stays entirely below zero with any class removed, the conclusion does not rest on one class.
""")
code(r"""
def ci_without(d, drop):
    keep = [i for i, c in enumerate(CLASS_NAMES[d]) if c not in drop]
    delta = BOOT_F1[("B", d)][:, keep].mean(axis=1) - BOOT_F1[("A", d)][:, keep].mean(axis=1)
    f1 = decomp[(decomp.split == "test") & (decomp.domain == d)]
    observed = (f1.B_f1.to_numpy()[keep] - f1.A_f1.to_numpy()[keep]).mean()
    low, high = np.percentile(delta, [2.5, 97.5])
    return {"observed": observed, "low": low, "high": high, "p_b_ge_a": float((delta >= 0).mean())}


sens_rows = []
for d in DOMAINS:
    variants = [("none", [])] + [(c, [c]) for c in CLASS_NAMES[d]]
    if d == "skin":
        variants.append(("df + vasc", ["df", "vasc"]))
    for label, drop in variants:
        sens_rows.append({"domain": d, "dropped": label, **ci_without(d, drop)})
sens = pd.DataFrame(sens_rows)
sens["excludes_zero"] = (sens.high < 0) | (sens.low > 0)
print((sens.assign(**{k: 100 * sens[k] for k in ["observed", "low", "high"]})).round(1).to_string(index=False))

skin_sens = sens[sens.domain == "skin"].set_index("dropped")
veh_sens = sens[sens.domain == "vehicle"].set_index("dropped")
skin_loo_below_zero = bool((skin_sens.drop(index=["none", "df + vasc"]).high < 0).all())
for macro, row in [("noDf", skin_sens.loc["df"]), ("noDfVasc", skin_sens.loc["df + vasc"]), ("vehNoBus", veh_sens.loc["Bus"])]:
    NUMBERS[macro + "Obs"], NUMBERS[macro + "Lo"], NUMBERS[macro + "Hi"] = (signed(row[k]) for k in ["observed", "low", "high"])

# balanced accuracy without df
keep = [i for i, c in enumerate(CLASS_NAMES["skin"]) if c != "df"]
delta_bal = np.nanmean(BOOT_REC[("B", "skin")][:, keep], axis=1) - np.nanmean(BOOT_REC[("A", "skin")][:, keep], axis=1)
lo_b, hi_b = np.percentile(delta_bal, [2.5, 97.5])
NUMBERS.update(noDfBalLo=signed(lo_b), noDfBalHi=signed(hi_b))
print(f"\nskin, balanced accuracy without df: 95% CI [{100 * lo_b:+.1f}, {100 * hi_b:+.1f}]")

latex = ["\\begin{tabular}{lrr}", "\\toprule", "Skin classes scored & B $-$ A macro-F1 & 95\\% CI \\\\", "\\midrule"]
for label, row in skin_sens.iterrows():
    name = "all seven" if label == "none" else f"without {label}"
    latex.append(f"{name} & {signed(row['observed'])} & [{signed(row['low'])}, {signed(row['high'])}] \\\\")
latex += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables" / "sensitivity.tex").write_text("\n".join(latex) + "\n")
print("saved tables/sensitivity.tex")
""")

# ======================================================================= 6. False alarms + confidence
md(r"""
## 6. B's characteristic mistake: false alarms on the rare, heavily weighted classes

**What:** for every skin class, count **false alarms** (the model says this class, the truth is another) for A and B, on validation
*and* test, next to the class weight each class had in training. Then compare how **confident** A and B are overall.
**Concept, what a class weight does to decisions.** Training minimised a *weighted* cross-entropy: a mistake on dermatofibroma
cost 13.17 times a normal one, a mistake on a common mole (nv) only 0.21. A model that fits this objective perfectly learns
probabilities proportional to *weight × true probability*, so it says "df" instead of "nv" as soon as
$13.17\cdot P(\text{df}) > 0.21\cdot P(\text{nv})$, i.e. when df is merely **1/62 as likely** as nv. That is deliberate (rare
diseases must not be ignored), but it means every bit of uncertainty is resolved *towards the rare classes*.
**The prediction this gives us:** if sharing makes B's skin features even slightly blurrier (less certain), B should raise *more*
rare-class false alarms than A — on both splits, not just one — and be less confident overall. Two independent splits agreeing
is the difference between a pattern and a coincidence.
**Concept, entropy:** a single number for how spread out a probability vector is: 0 = all mass on one class (certain), higher =
more spread (unsure). Like the "uncertainty" a search would have between equally good frontier nodes.
""")
code(r"""
fa_rows = []
for split in SPLITS_USED:
    for exp in EXPS:
        s = STORED[(split, exp, "skin")]
        row = {"split": split, "model": exp}
        for i, c in enumerate(CLASS_NAMES["skin"]):
            row[c] = int(((s["pred"] == i) & (s["true"] != i)).sum())
        fa_rows.append(row)
false_alarms = pd.DataFrame(fa_rows).set_index(["split", "model"])
print("skin false alarms per predicted class (class weight in brackets):")
print(false_alarms.rename(columns={c: f"{c} ({class_weights['skin'][c]:.2f})" for c in CLASS_NAMES["skin"]}).to_string())

RARE = ["df", "vasc"]          # the two classes with the largest weights (13.17 and 9.35)
assert sorted(class_weights["skin"], key=class_weights["skin"].get)[-2:] == ["vasc", "df"]
rare_fa = {(s, e): int(false_alarms.loc[(s, e), RARE].sum()) for s in SPLITS_USED for e in EXPS}
for s in SPLITS_USED:
    print(f"{s:4s}: df + vasc false alarms  A = {rare_fa[(s, 'A')]}  B = {rare_fa[(s, 'B')]}")


def entropy(p):
    q = np.clip(p, 1e-12, 1)
    return -(p * np.log(q)).sum(axis=1)


conf_rows = []
for split in SPLITS_USED:
    for d in DOMAINS:
        ea, eb = entropy(STORED[(split, "A", d)]["prob"]), entropy(STORED[(split, "B", d)]["prob"])
        conf_rows.append({"split": split, "domain": d, "A_entropy": ea.mean(), "B_entropy": eb.mean(),
                          "A_maxprob": STORED[(split, "A", d)]["prob"].max(1).mean(),
                          "B_maxprob": STORED[(split, "B", d)]["prob"].max(1).mean(),
                          "share_B_less_sure": float((eb > ea).mean())})
confidence = pd.DataFrame(conf_rows)
print("\n" + confidence.round(3).to_string(index=False))

prediction_holds = all(rare_fa[(s, "B")] > rare_fa[(s, "A")] for s in SPLITS_USED) and \
                   bool((confidence.B_entropy > confidence.A_entropy).all())
print("\nPREDICTION (more rare-class false alarms under B on both splits, and B less confident everywhere):",
      "CONFIRMED" if prediction_holds else "NOT CONFIRMED")

odds = {c: class_weights["skin"]["nv"] / class_weights["skin"][c] for c in RARE}   # decision odds vs nv (Section 6 text)
cs = confidence.set_index(["split", "domain"])
NUMBERS.update(
    rareFaValA=rare_fa[("val", "A")], rareFaValB=rare_fa[("val", "B")],
    rareFaTestA=rare_fa[("test", "A")], rareFaTestB=rare_fa[("test", "B")],
    dfOdds=f"{1 / odds['df']:.0f}", vascOdds=f"{1 / odds['vasc']:.0f}",
    entSkinTestA=f"{cs.loc[('test', 'skin'), 'A_entropy']:.3f}", entSkinTestB=f"{cs.loc[('test', 'skin'), 'B_entropy']:.3f}",
    entSkinValA=f"{cs.loc[('val', 'skin'), 'A_entropy']:.3f}", entSkinValB=f"{cs.loc[('val', 'skin'), 'B_entropy']:.3f}",
    entVehTestA=f"{cs.loc[('test', 'vehicle'), 'A_entropy']:.3f}", entVehTestB=f"{cs.loc[('test', 'vehicle'), 'B_entropy']:.3f}",
    lessSureSkinTest=f"{100 * cs.loc[('test', 'skin'), 'share_B_less_sure']:.0f}",
)

latex = ["\\begin{tabular}{lr" + "rr" * 2 + "}", "\\toprule",
         " & & \\multicolumn{2}{c}{Validation} & \\multicolumn{2}{c}{Test} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Predicted class & Weight & A & B & A & B \\\\", "\\midrule"]
for c in sorted(CLASS_NAMES["skin"], key=lambda c: -class_weights["skin"][c]):
    latex.append(f"{c} & {class_weights['skin'][c]:.2f} & " + " & ".join(
        str(int(false_alarms.loc[(s, e), c])) for s in SPLITS_USED for e in EXPS) + " \\\\")
latex += ["\\midrule", "Mean entropy (all skin images) & & " + " & ".join(
    f"{cs.loc[(s, 'skin'), f'{e}_entropy']:.3f}" for s in SPLITS_USED for e in EXPS) + " \\\\", "\\bottomrule", "\\end{tabular}"]
(OUT / "tables" / "false_alarms.tex").write_text("\n".join(latex) + "\n")
print("saved tables/false_alarms.tex")
""")

# ======================================================================= 7. Selection check
md(r"""
## 7. Was B handicapped by its epoch choice?

**What:** B has one trunk, so Phase 3 picked one epoch for both domains (best *mean* validation macro-F1), while each A model picked
its own best epoch. That rule could have forced B to use an epoch that was poor for skin. From Phase 3's log (validation only),
compare each model's chosen epoch with the epoch that would have been best for that domain alone.
**Why:** if B's skin-best epoch differed, part of the skin gap would be a *selection* artefact, not a cost of sharing.
""")
code(r"""
sel_rows = []
for exp in EXPS:
    for d in DOMAINS:
        h = d3_history[(d3_history.experiment == exp) & (d3_history.domain == d)].set_index("epoch")["macro_f1"]
        sel_rows.append({"model": exp, "domain": d, "chosen_epoch": chosen_epoch[(exp, d)], "own_best_epoch": int(h.idxmax()),
                         "val_f1_chosen": h[chosen_epoch[(exp, d)]], "val_f1_own_best": h.max(),
                         "cost_of_joint_choice": h.max() - h[chosen_epoch[(exp, d)]]})
selection = pd.DataFrame(sel_rows)
print(selection.round(4).to_string(index=False))
b_skin = selection[(selection.model == "B") & (selection.domain == "skin")].iloc[0]
b_veh = selection[(selection.model == "B") & (selection.domain == "vehicle")].iloc[0]
NUMBERS.update(bSkinOwnBest=int(b_skin.own_best_epoch), bVehSelCost=f"{100 * b_veh.cost_of_joint_choice:.1f}")
print(f"\nB's skin-best epoch is {int(b_skin.own_best_epoch)}, chosen epoch {int(b_skin.chosen_epoch)}: the joint choice cost skin "
      f"{100 * b_skin.cost_of_joint_choice:.1f} validation points (it cost vehicles {100 * b_veh.cost_of_joint_choice:.1f}).")
""")

# ======================================================================= 8. Models + validation images
md(r"""
## 8. Reload the trained models and the validation images

**What:** the Phase 3 model definitions (copied unchanged), filled with the chosen checkpoints, plus the validation images
through Phase 2's evaluation transform and Phase 3's 256-px cache. The dry run uses a small validation sample.
**Why validation, not test:** Sections 9–11 look *inside* the models. Anything learned there must not come from the test set,
so the images are validation images (already used in Phase 3 to pick epochs, so using them again leaks nothing new).
""")
code(r"""
skin_path_of = {}
for path in sorted(HAM_ROOT.rglob("*.jpg")):       # sorted: the uppercase copy comes first, the one Phase 2 kept
    if path.stem not in skin_path_of:
        skin_path_of[path.stem] = str(path)

val_tables = {}
for d in DOMAINS:
    table = split_tables[("val", d)].copy()
    table["path"] = table["image_id"].map(skin_path_of) if d == "skin" else [str(VEH_ROOT / i) for i in table["image_id"]]
    assert len(table) == {"skin": 1542, "vehicle": 2088}[d], f"{d} val: wrong size. Attach the LATEST Phase 2 outputs."
    assert table["path"].notna().all() and all(Path(p).exists() for p in table["path"]), f"{d}: image files missing"
    if QUICK:
        table = table.sample(QUICK_N, random_state=SEED).sort_index()
    val_tables[d] = table                      # keeps the original row numbers, to match the stored predictions
    print(f"{d:7s} val: {len(table):,} images")


def load_rgb(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToImage(), T.ToDtype(torch.float32, scale=True),
                     T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
shrink = T.Resize(256)      # Phase 3's cache size: the eval transform resizes to 256 anyway, so nothing changes


def load_small(path):
    return np.asarray(shrink(load_rgb(path)))


start = time.time()
with ThreadPoolExecutor(max_workers=4) as pool:
    cache = {d: list(pool.map(load_small, val_tables[d]["path"])) for d in DOMAINS}
for d in DOMAINS:
    for path in val_tables[d]["path"].tolist()[:5]:
        assert torch.equal(eval_tf(Image.fromarray(load_small(path))), eval_tf(load_rgb(path)))
print(f"cached {sum(len(v) for v in cache.values()):,} images in {(time.time() - start) / 60:.1f} min")


class CachedImages(Dataset):
    def __init__(self, arrays, labels):
        self.arrays, self.labels = arrays, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return eval_tf(Image.fromarray(self.arrays[i])), self.labels[i]


loaders = {d: DataLoader(CachedImages(cache[d], val_tables[d]["label_idx"].tolist()), batch_size=EVAL_BATCH, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda") for d in DOMAINS}


def new_head(domain):
    return nn.Linear(2048, K[domain])


def independent_resnet50(domain):
    model = resnet50(weights=None)       # weights come from the checkpoint
    model.fc = new_head(domain)
    return model


class SharedResNet(nn.Module):
    # Experiment B, identical to the Phase 3 definition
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


def load_weights(file_name, model):
    state = torch.load(CKPT_SRC / file_name, map_location="cpu", weights_only=False)   # our own Phase 3 file
    model.load_state_dict(state["model"])               # strict: every weight name and shape must match
    return model.to(DEVICE, memory_format=torch.channels_last).eval(), state["epoch"]


models = {}
for d in DOMAINS:
    models[("A", d)], epoch = load_weights(f"A_{d}_best.pt", independent_resnet50(d))
    assert epoch == chosen_epoch[("A", d)], f"A {d}: checkpoint epoch {epoch} is not the logged best epoch"
shared, epoch = load_weights("B_best.pt", SharedResNet())
assert epoch == chosen_epoch[("B", "skin")], "B: checkpoint epoch is not the logged best epoch"
models[("B", "skin")] = models[("B", "vehicle")] = shared
params_A = count_params(models[("A", "skin")]) + count_params(models[("A", "vehicle")])
assert (params_A, count_params(shared)) == (47_038_603, 23_540_107)
print(f"loaded A_skin (epoch {chosen_epoch[('A', 'skin')]}), A_vehicle (epoch {chosen_epoch[('A', 'vehicle')]}), "
      f"B (epoch {chosen_epoch[('B', 'skin')]}); parameter counts match Phase 3")
""")

# ======================================================================= 9. Audit B + BN statistics collection
md(r"""
## 9. Reproducibility audit, part 2: the models still give the answers they gave in Phase 3

**What:** run every chosen model over the validation images once more and compare, image by image, with the predictions Phase 3
stored. During the same pass we quietly record what flows *into* every BatchNorm layer (used in Section 10).
**Why:** Section 3 showed our numbers follow from the stored files; this shows the stored files follow from the **models** —
the chain checkpoint → predictions → metrics → report is closed. Tiny probability differences are expected (GPU arithmetic in
half precision is not bit-identical between runs, and stored probabilities were rounded to 4 decimals); the predicted classes
should agree.
**Concept, a forward hook:** a small function PyTorch calls every time a chosen layer runs, handing us its input. We use it to
add up, per channel, the sum and sum of squares of the features entering each BatchNorm layer — enough to get their mean and
variance without storing any feature maps.
""")
code(r"""
class InputStats:
    # Forward pre-hook: accumulates per-channel sum and sum of squares of a layer's input
    def __init__(self):
        self.count, self.total, self.total_sq = 0, 0.0, 0.0

    def __call__(self, module, inputs):
        x = inputs[0].detach().float()
        self.count += x.shape[0] * x.shape[2] * x.shape[3]
        self.total = self.total + x.sum(dim=(0, 2, 3)).double().cpu()
        self.total_sq = self.total_sq + (x * x).sum(dim=(0, 2, 3)).double().cpu()

    def mean_var(self):
        mean = self.total / self.count
        return mean, self.total_sq / self.count - mean ** 2


def batchnorm_layers(model, domain):
    # Layer 0 = the stem's BatchNorm (never shared, even in B); layers 1-52 = the trunk's BatchNorms (shared in B)
    if isinstance(model, SharedResNet):
        stem_bn, body = model.stems[domain][1], list(model.trunk[:4])
    else:
        stem_bn, body = model.bn1, [model.layer1, model.layer2, model.layer3, model.layer4]
    layers = [stem_bn] + [m for block in body for m in block.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(layers) == 53
    return layers


def autocast():
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP)


BN_STATS, NEW_PRED, NEW_PROB = {}, {}, {}
for (exp, d), model in models.items():
    layers = batchnorm_layers(model, d)
    recorders = [InputStats() for _ in layers]
    handles = [layer.register_forward_pre_hook(r) for layer, r in zip(layers, recorders)]
    logits = []
    with torch.no_grad():
        for x, _ in loaders[d]:
            x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            with autocast():
                out = model(x, d) if isinstance(model, SharedResNet) else model(x)
            logits.append(out.float().cpu())
    for h in handles:
        h.remove()
    logits = torch.cat(logits)
    NEW_PROB[(exp, d)] = torch.softmax(logits, dim=1).numpy()
    NEW_PRED[(exp, d)] = logits.argmax(dim=1).numpy()
    BN_STATS[(exp, d)] = [(r.mean_var(), layer.running_mean.detach().double().cpu(), layer.running_var.detach().double().cpu())
                          for r, layer in zip(recorders, layers)]

repro_rows = []
for (exp, d) in models:
    rows = val_tables[d].index.to_numpy()                      # positions in the full validation table
    stored = STORED[("val", exp, d)]
    agree = float((NEW_PRED[(exp, d)] == stored["pred"][rows]).mean())
    max_prob_diff = float(np.abs(NEW_PROB[(exp, d)] - stored["prob"][rows]).max())
    new_f1 = f1_score(stored["true"][rows], NEW_PRED[(exp, d)], average="macro", labels=list(range(K[d])), zero_division=0)
    old_f1 = f1_score(stored["true"][rows], stored["pred"][rows], average="macro", labels=list(range(K[d])), zero_division=0)
    repro_rows.append({"model": exp, "domain": d, "images": len(rows), "same_class": agree,
                       "max_prob_difference": max_prob_diff, "macro_f1_stored": old_f1, "macro_f1_now": new_f1})
repro = pd.DataFrame(repro_rows)
print(repro.round(5).to_string(index=False))
REPRO_OK = bool((repro.same_class >= 0.995).all() and (abs(repro.macro_f1_now - repro.macro_f1_stored) <= 0.005).all())
assert REPRO_OK, "reloaded models disagree with Phase 3's stored predictions"
NUMBERS.update(reproAgreeMin=f"{100 * repro.same_class.min():.2f}", reproMaxProb=f"{repro.max_prob_difference.max():.4f}",
               reproFoneMax=f"{100 * (repro.macro_f1_now - repro.macro_f1_stored).abs().max():.2f}",
               reproImages=latex_number(int(repro.drop_duplicates('domain').images.sum())))
print("AUDIT PART 2 PASSED: the reloaded checkpoints reproduce Phase 3's stored validation predictions")
""")

# ======================================================================= 10. BatchNorm mechanism
md(r"""
## 10. Mechanism 1: shared BatchNorm uses a "ruler" built mostly from vehicles

**Concept, BatchNorm statistics.** Each BatchNorm layer re-centres and re-scales every channel: subtract a mean, divide by a
standard deviation. During training it uses the current batch; it also keeps a **running average** of those batch statistics,
and at test time it uses only that stored average — its "ruler".
In **B**, every training step sent **46 skin + 64 vehicle** images through the shared trunk *together*, so each of the 52 shared
rulers was built from a mixture that is 58% vehicle. Skin and vehicle features are far apart (Phase 2: skin images are about twice
as bright), so one ruler cannot fit both.

**Three predictions, written before measuring:**
1. *The ruler is a blend.* If we write B's stored mean as a mix $\alpha\cdot\mu_{skin} + (1-\alpha)\cdot\mu_{vehicle}$ of the two
   domains' feature means, the fitted skin share $\alpha$ should sit near **46/110 = 0.42**.
2. *Skin fits the ruler worse than vehicles do.* Measured as the gap between each domain's actual feature distribution and the
   stored statistics, skin's mismatch in B's shared layers should exceed vehicle's.
3. *It is the sharing, not BatchNorm itself.* A's layers (each built from one domain only) and B's own **stems** (never shared)
   should show a much smaller mismatch.

**Concept, the mismatch measure (KL divergence).** For each channel we compare two bell curves: the one the features actually
follow (mean and variance we measured) and the one the layer assumes (its stored mean and variance). The KL divergence is
0 when they are identical and grows as they drift apart. We take the median over a layer's channels (robust to a few odd
channels), then average over layers.
**Caveat, stated honestly:** stored statistics were collected on *augmented training* images and validation images are not
augmented, so even A shows some mismatch. That is exactly why A is the baseline: the evidence is B's mismatch *beyond* A's.
""")
code(r"""
EPS = 1e-5                     # BatchNorm's own epsilon


def kl_gauss(mu_d, var_d, mu_r, var_r):
    var_d, var_r = var_d + EPS, var_r + EPS
    return 0.5 * (torch.log(var_r / var_d) + (var_d + (mu_d - mu_r) ** 2) / var_r - 1.0)


mismatch = {}                  # (model, domain) -> median KL per layer (53 values)
for key, layers in BN_STATS.items():
    mismatch[key] = np.array([float(kl_gauss(m, v, mu_r, var_r).median()) for (m, v), mu_r, var_r in layers])

shared_layers = slice(1, 53)
summary = {key: float(values[shared_layers].mean()) for key, values in mismatch.items()}
stem = {key: float(values[0]) for key, values in mismatch.items()}
for key in mismatch:
    print(f"{key[0]} {key[1]:7s}: mean mismatch over trunk layers {summary[key]:.3f} | stem layer {stem[key]:.3f}")

# Prediction 1: B's stored means are a skin/vehicle blend; fit alpha per shared layer (least squares, closed form)
alphas = []
for layer in range(1, 53):
    (mu_s, _), mu_r, _ = BN_STATS[("B", "skin")][layer]
    (mu_v, _), _, _ = BN_STATS[("B", "vehicle")][layer]
    direction = mu_s - mu_v
    alphas.append(float(((mu_r - mu_v) @ direction) / (direction @ direction)))
alphas = np.array(alphas)
mix = BATCH["skin"] / (BATCH["skin"] + BATCH["vehicle"])
alpha_med, alpha_q1, alpha_q3 = np.median(alphas), *np.percentile(alphas, [25, 75])
print(f"\nfitted skin share alpha over the 52 shared layers: median {alpha_med:.2f} (middle half {alpha_q1:.2f}-{alpha_q3:.2f}); "
      f"training mix {BATCH['skin']}/{BATCH['skin'] + BATCH['vehicle']} = {mix:.2f}")

# Per-layer gap between the two domains' feature means, in units of the layer's stored standard deviation
domain_gap = []
for layer in range(1, 53):
    (mu_s, _), mu_r, var_r = BN_STATS[("B", "skin")][layer]
    (mu_v, _), _, _ = BN_STATS[("B", "vehicle")][layer]
    domain_gap.append(float(((mu_s - mu_v).abs() / (var_r + EPS).sqrt()).median()))

p1 = abs(alpha_med - mix) <= 0.15
p2 = summary[("B", "skin")] > summary[("B", "vehicle")]
excess_skin = summary[("B", "skin")] - summary[("A", "skin")]
excess_veh = summary[("B", "vehicle")] - summary[("A", "vehicle")]
p3 = excess_skin > 0 and abs(stem[("B", "skin")] - stem[("A", "skin")]) < excess_skin
print(f"PREDICTION 1 (blend near {mix:.2f}):", "CONFIRMED" if p1 else "NOT CONFIRMED")
print("PREDICTION 2 (skin mismatch > vehicle mismatch in B's shared layers):", "CONFIRMED" if p2 else "NOT CONFIRMED")
print(f"PREDICTION 3 (sharing adds mismatch for skin: B - A = {excess_skin:+.3f}; vehicles {excess_veh:+.3f}; "
      f"unshared stems close to A):", "CONFIRMED" if p3 else "NOT CONFIRMED")
NUMBERS.update(
    alphaMed=f"{alpha_med:.2f}", alphaLo=f"{alpha_q1:.2f}", alphaHi=f"{alpha_q3:.2f}", mixShare=f"{mix:.2f}",
    vehMixPct=f"{100 * (1 - mix):.0f}",
    klBSkin=f"{summary[('B', 'skin')]:.2f}", klBVeh=f"{summary[('B', 'vehicle')]:.2f}",
    klASkin=f"{summary[('A', 'skin')]:.2f}", klAVeh=f"{summary[('A', 'vehicle')]:.2f}",
    klRatioSkinVeh=f"{summary[('B', 'skin')] / summary[('B', 'vehicle')]:.1f}",
    klStemBSkin=f"{stem[('B', 'skin')]:.2f}", klStemASkin=f"{stem[('A', 'skin')]:.2f}",
    domainGapMed=f"{np.median(domain_gap):.2f}",
    bnPredOne="confirmed" if p1 else "not confirmed", bnPredTwo="confirmed" if p2 else "not confirmed",
    bnPredThree="confirmed" if p3 else "not confirmed",
)
BN_TABLE = pd.DataFrame({f"{e}_{d}": v for (e, d), v in mismatch.items()})
BN_TABLE.index.name = "layer"
BN_TABLE.to_csv(OUT / "batchnorm_mismatch.csv")
""")

# ======================================================================= 11. Weight drift
md(r"""
## 11. Mechanism 2: the vehicle task holds the shared trunk close to ImageNet

**Concept, weight drift.** Every model started from the same ImageNet weights. Training is a local search (think hill climbing)
from that start; the **relative drift** of a layer group is how far its weights walked, as a fraction of their starting size:
$\|W - W_0\| / \|W_0\|$.
**Why it matters here.** ImageNet already contains buses, cars, motorcycles and trucks, so vehicle classification needs little
change (Phase 3: vehicles reached about 90% after one epoch). Dermoscopy images look nothing like ImageNet, so skin needs the
trunk to move. In B one trunk serves both, and every step's update is the *sum* of both domains' pulls.
**The prediction:** A-skin's trunk drifts the most, A-vehicle's the least, and B's shared trunk lands **in between** —
held back by the vehicle task. That would explain both Phase 4 findings at once: B's skin features are less specialised
(lower clean accuracy) but more ImageNet-like and more regularised (Phase 4: more robust to noise and brightness on skin).
**Fair comparison:** drift grows with training time, and B's chosen checkpoint is from epoch 8 while A's are from epochs 12 and 11.
So we compare the **end-of-training (epoch 12) weights of all three**, which Phase 3 saved for resuming.
""")
code(r"""
imagenet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).state_dict()     # the common starting point
CONV_NAMES = {n for n, t in imagenet.items() if t.ndim == 4}
assert len(CONV_NAMES) == 53
STAGES = {"stem": ["conv1."], "layer1": ["layer1."], "layer2": ["layer2."], "layer3": ["layer3."], "layer4": ["layer4."],
          "trunk": ["layer1.", "layer2.", "layer3.", "layer4."]}


def conv_weights(state, domain=None):
    # {ResNet50 name: weight} for all 53 convolutions; B's modules are renamed (stems.<domain>.0 -> conv1, trunk.0 -> layer1, ...)
    out = {}
    for name, tensor in state.items():
        if tensor.ndim != 4:
            continue                                       # convolution kernels only
        if domain is None:                                 # an A model already uses the ResNet50 names
            out[name] = tensor
        elif name.startswith(f"stems.{domain}.0."):
            out["conv1." + name.split(".")[-1]] = tensor
        elif name.startswith("trunk."):
            parts = name.split(".")
            out[".".join([f"layer{int(parts[1]) + 1}"] + parts[2:])] = tensor
    assert set(out) == CONV_NAMES, "renamed weights do not match ResNet50's 53 convolutions"
    return out


def drift(weights):
    # relative drift ||W - W0|| / ||W0|| per stage, W0 = ImageNet
    rows = {}
    for stage, prefixes in STAGES.items():
        names = [n for n in weights if n.startswith(tuple(prefixes))]
        moved = sum(float(((weights[n].float() - imagenet[n].float()) ** 2).sum()) for n in names)
        size = sum(float((imagenet[n].float() ** 2).sum()) for n in names)
        rows[stage] = math.sqrt(moved / size)
    return rows


# End-of-training (epoch 12) weights of all three, so every model trained equally long
last_A = torch.load(CKPT_SRC / "A_last.pt", map_location="cpu", weights_only=False)
last_B = torch.load(CKPT_SRC / "B_last.pt", map_location="cpu", weights_only=False)
assert last_A["epochs_done"] == last_B["epochs_done"] == d3_config["epochs"]
drift_table = pd.DataFrame({
    "A-skin": drift(conv_weights(last_A["parts"]["skin"]["model"])),
    "A-vehicle": drift(conv_weights(last_A["parts"]["vehicle"]["model"])),
    "B, skin stem": drift(conv_weights(last_B["parts"]["shared"]["model"], "skin")),
    "B, vehicle stem": drift(conv_weights(last_B["parts"]["shared"]["model"], "vehicle")),
}).T
del last_A, last_B
print((100 * drift_table).round(2).to_string())
drift_table.to_csv(OUT / "weight_drift.csv")

a_s, a_v, b_ = drift_table.loc["A-skin", "trunk"], drift_table.loc["A-vehicle", "trunk"], drift_table.loc["B, skin stem", "trunk"]
position = (b_ - a_v) / (a_s - a_v)
p4 = a_s > b_ > a_v
print(f"\ntrunk drift after {d3_config['epochs']} epochs: A-skin {100 * a_s:.2f}% | B {100 * b_:.2f}% | A-vehicle {100 * a_v:.2f}% "
      f"-> B sits {100 * position:.0f}% of the way from A-vehicle to A-skin")
print("PREDICTION 4 (A-skin > B > A-vehicle):", "CONFIRMED" if p4 else "NOT CONFIRMED")
NUMBERS.update(driftASkin=f"{100 * a_s:.1f}", driftAVeh=f"{100 * a_v:.1f}", driftB=f"{100 * b_:.1f}",
               driftPosition=f"{100 * position:.0f}", driftPred="confirmed" if p4 else "not confirmed",
               driftStemASkin=f"{100 * drift_table.loc['A-skin', 'stem']:.1f}",
               driftStemBSkin=f"{100 * drift_table.loc['B, skin stem', 'stem']:.1f}")

# Figure: the two mechanisms side by side
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [3, 2]})
ax = axes[0]
styles = {("B", "skin"): ("#b5523b", "-", "B, skin"), ("B", "vehicle"): ("#3b6fb5", "-", "B, vehicle"),
          ("A", "skin"): ("#b5523b", ":", "A-skin (own data only)"), ("A", "vehicle"): ("#3b6fb5", ":", "A-vehicle (own data only)")}
for key, (colour, line, label) in styles.items():
    ax.plot(range(53), mismatch[key], color=colour, ls=line, lw=1.3, label=label)
ax.axvspan(-0.5, 0.5, color="grey", alpha=0.15)
ax.set_yscale("log")
ax.set_xlabel("BatchNorm layer (0 = stem, never shared; 1–52 = trunk, shared in B)")
ax.set_ylabel("feature vs stored statistics\n(median KL divergence)")
ax.set_title("(a) BatchNorm mismatch on validation images")
ax.legend(fontsize=7, ncol=2)
ax = axes[1]
x = np.arange(4)
for offset, (row, colour, label) in zip([-0.27, 0, 0.27], [("A-skin", "#b5523b", "A-skin"),
                                                          ("B, skin stem", "#7a5aa6", "B (shared trunk)"),
                                                          ("A-vehicle", "#3b6fb5", "A-vehicle")]):
    ax.bar(x + offset, 100 * drift_table.loc[row, ["layer1", "layer2", "layer3", "layer4"]], width=0.27, color=colour, label=label)
ax.set_xticks(x, ["layer1", "layer2", "layer3", "layer4"])
ax.set_ylabel("relative drift from ImageNet (%)")
ax.set_title("(b) Weight drift after 12 epochs")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "figures" / "mechanisms.pdf"); plt.show()
""")

# ======================================================================= 12. Evidence summary
md(r"""
## 12. The evidence, in one place

**What:** every prediction this notebook tested, with its outcome as measured above (nothing here is typed by hand).
""")
code(r"""
evidence = pd.DataFrame([
    ("Audit 1: every Phase 3/4 headline number and all bootstrap draws reproduce from stored files",
     bool(audit_table["match"].all())),
    ("Audit 2: reloaded checkpoints reproduce Phase 3's stored validation predictions", REPRO_OK),
    ("Skin gap is not one class: interval stays below 0 when any single class is removed", skin_loo_below_zero),
    ("Vehicle 'no difference' survives removing any single class",
     not bool(veh_sens.drop(index="none").excludes_zero.any())),
    ("B raises more df/vasc false alarms than A on BOTH splits and is less confident everywhere", prediction_holds),
    ("B's joint epoch choice did not cost skin anything on validation", b_skin.cost_of_joint_choice == 0.0),
    (f"BatchNorm 1: B's stored statistics are a blend near the {mix:.2f} skin share", p1),
    ("BatchNorm 2: skin features fit B's shared statistics worse than vehicle features do", p2),
    ("BatchNorm 3: the extra skin mismatch comes from sharing (A and unshared stems lower)", p3),
    ("Drift: B's shared trunk lies between A-vehicle and A-skin (vehicle task holds it near ImageNet)", p4),
], columns=["claim", "measured outcome holds"])
print(evidence.to_string(index=False))
evidence.to_csv(OUT / "evidence.csv", index=False)
""")

# ======================================================================= 13. Exports
md(r"""
## 13. Exports for the report

**What:** every number the report quotes (`numbers_phase5.tex`), the same numbers as JSON, the audit table, and one zip with all
tables, figures and CSVs. As in every phase, the report reads generated numbers, so it can never disagree with this notebook.
""")
code(r"""
audit_all = audit_table.copy()
for _, r in repro.iterrows():
    audit_all.loc[len(audit_all)] = {"item": f"Phase 3 val predictions re-generated {r['model']} {r['domain']} (share same class)",
                                     "reported": 1.0, "recomputed": round(r["same_class"], 5),
                                     "difference": 1 - r["same_class"], "tolerance": 0.005, "match": r["same_class"] >= 0.995}
audit_all.to_csv(OUT / "audit.csv", index=False)
NUMBERS.update(auditN=int(len(audit_table)), auditAllMatch="yes" if bool(audit_table["match"].all()) else "no",
               bootDraws=latex_number(2 * 2 * BOOT_N),
               weightsSavedMb=f"{float(d4_numbers['weightsMbA']) - float(d4_numbers['weightsMbB']):.0f}")
# Macro names must not clash with the Phase 2-4 number files the report also loads
earlier = set()
for f in [D4_OUT / "numbers_phase4.tex", D3_OUT / "numbers_phase3.tex", SPLITS.parent / "numbers.tex"]:
    earlier |= {line.split("{\\")[1].split("}")[0] for line in f.read_text().splitlines() if line.startswith("\\newcommand")}
assert all(name.isalpha() for name in NUMBERS), "LaTeX macro names may contain letters only"
clash = earlier & set(NUMBERS)
assert not clash, f"macro names already used by earlier phases: {clash}"

lines = ["% Generated by the Phase 5 notebook. Do not edit by hand: rerun the notebook instead."]
lines += ["\\newcommand{\\" + name + "}{" + str(value) + "}" for name, value in NUMBERS.items()]
(OUT / "numbers_phase5.tex").write_text("\n".join(lines) + "\n")
with open(OUT / "numbers_phase5.json", "w") as f:
    json.dump(NUMBERS, f, indent=1)
decomp.to_csv(OUT / "gap_decomposition.csv", index=False)
sens.to_csv(OUT / "sensitivity.csv", index=False)
false_alarms.to_csv(OUT / "false_alarms.csv")
confidence.to_csv(OUT / "confidence.csv", index=False)
selection.to_csv(OUT / "selection.csv", index=False)
repro.to_csv(OUT / "val_reproduction.csv", index=False)

final_zip = OUT / "F26-8_phase5_outputs.zip"
final_zip.unlink(missing_ok=True)
with zipfile.ZipFile(final_zip, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        relative = path.relative_to(OUT)
        if path.is_file() and path.suffix != ".zip" and not any(p.startswith(".") or p == "quick" for p in relative.parts):
            archive.write(path, relative)
            print(f"  {relative}")
print(f"{final_zip.name}: {final_zip.stat().st_size / 1e6:.1f} MB")
print(f"\ntotal notebook time: {(time.time() - NOTEBOOK_START) / 60:.1f} min")
""")

md(r"""
## Summary

- **Reproducibility, measured:** every Phase 3 and Phase 4 headline number, error count and all 40,000 bootstrap draws were
  regenerated from stored files (Section 3), and the reloaded checkpoints regenerate Phase 3's stored validation predictions
  (Section 9). Checkpoint → predictions → metrics → report is a closed, checked chain.
- **Where the skin gap lives (Sections 4–7):** an exact per-class decomposition; a leave-one-class-out bootstrap that tests whether
  the verdict rests on one tiny class; B's characteristic error (rare-class false alarms, on both splits) explained by how class
  weights turn uncertainty into rare-class guesses; and a check that B's joint epoch choice was not to blame.
- **Why (Sections 10–11):** two mechanisms, each tested against predictions written beforehand — shared BatchNorm statistics that
  are a skin/vehicle blend, and a shared trunk held close to ImageNet by the vehicle task. Section 12 lists which predictions the
  measurements confirmed and which they did not; a failed prediction is reported, not hidden.
- The report (`F26-8.pdf`) reads every number from `numbers_phase5.tex`, generated above.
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
