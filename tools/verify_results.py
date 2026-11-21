"""Re-derive the project's headline test results from the stored prediction files, on any laptop (no GPU, no images).

    pip install numpy pandas scikit-learn
    python tools/verify_results.py

What it checks (the same audit as Section 3 of notebooks/4_analysis.ipynb):
  1. Test macro-F1, balanced accuracy and accuracy of A and B in both domains, against the Phase 4 report numbers.
  2. All 40,000 paired-bootstrap draws (10,000 per domain and metric, resampled by lesion / vehicle group, seed 42),
     draw for draw, and the 95% confidence intervals of B - A.
Exit code 0 means every number matched.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent / "results"
SPLITS = ROOT / "phase2" / "splits"
P4 = ROOT / "phase4"
SEED, BOOT_N = 42, 10_000
DOMAINS = ["skin", "vehicle"]
CSV_NAME = {"skin": "ham10000", "vehicle": "vehicle"}
GROUP = {"skin": "lesion_id", "vehicle": "group_id"}
TOKEN = {"skin": "Skin", "vehicle": "Veh"}

label_maps = json.loads((SPLITS / "label_maps.json").read_text())
reported = json.loads((P4 / "numbers_phase4.json").read_text())
stored_boot = pd.read_csv(P4 / "bootstrap_deltas.csv")
failures = 0


def check(name, ok, detail):
    global failures
    failures += not ok
    print(f"[{'OK ' if ok else 'BAD'}] {name}: {detail}")


def to_float(s):
    return float(str(s).replace("$+$", "").replace("$-$", "-"))


def cm(true, pred, k):
    return np.bincount(true * k + pred, minlength=k * k).reshape(k, k)


def macro_f1(c):
    tp = np.diag(c)
    den = 2 * tp + (c.sum(0) - tp) + (c.sum(1) - tp)
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros(len(tp)), where=den > 0)))


def bal_acc(c):
    support = c.sum(1)
    present = support > 0
    return float(np.mean(np.diag(c)[present] / support[present]))


rng = np.random.default_rng(SEED)
for d in DOMAINS:
    table = pd.read_csv(SPLITS / f"{CSV_NAME[d]}_test.csv")
    k = len(label_maps[d])
    true = table["label_idx"].to_numpy()
    pred = {}
    for exp in ["A", "B"]:
        p = pd.read_csv(P4 / f"test_predictions_{exp}_{d}.csv")
        assert p["image_id"].tolist() == table["image_id"].tolist(), "prediction rows out of order"
        pred[exp] = p["predicted"].map(label_maps[d]).to_numpy()
        for metric, fn, name in [("macro-F1", lambda t, q: f1_score(t, q, average="macro", labels=list(range(k)),
                                                                     zero_division=0), "MacroF"),
                                 ("balanced accuracy", balanced_accuracy_score, "BalAcc"), ("accuracy", accuracy_score, "Acc")]:
            value = round(100 * fn(true, pred[exp]), 1)
            want = to_float(reported[f"tst{exp}{TOKEN[d]}{name}"])
            check(f"{d} {exp} {metric}", value == want, f"{value} (report: {want})")

    groups = list(table.groupby(GROUP[d]).indices.values())
    deltas = {"macro_f1": np.empty(BOOT_N), "bal_acc": np.empty(BOOT_N)}
    for b in range(BOOT_N):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        ca, cb = cm(true[idx], pred["A"][idx], k), cm(true[idx], pred["B"][idx], k)
        deltas["macro_f1"][b] = macro_f1(cb) - macro_f1(ca)
        deltas["bal_acc"][b] = bal_acc(cb) - bal_acc(ca)
    for metric, name in [("macro_f1", "MacroF"), ("bal_acc", "BalAcc")]:
        old = stored_boot[(stored_boot.domain == d) & (stored_boot.metric == metric)]["delta"].to_numpy()
        check(f"{d} bootstrap {metric}: {BOOT_N:,} draws", np.max(np.abs(deltas[metric] - old)) < 1e-9,
              f"max difference {np.max(np.abs(deltas[metric] - old)):.1e}")
        lo, hi = np.percentile(deltas[metric], [2.5, 97.5])
        want = (to_float(reported[f"boot{TOKEN[d]}{name}Lo"]), to_float(reported[f"boot{TOKEN[d]}{name}Hi"]))
        got = (round(100 * lo, 1), round(100 * hi, 1))
        check(f"{d} B - A {metric} 95% CI", got == want, f"[{got[0]:+.1f}, {got[1]:+.1f}] (report: [{want[0]:+.1f}, {want[1]:+.1f}])")

print("\nALL CHECKS PASSED" if failures == 0 else f"\n{failures} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
