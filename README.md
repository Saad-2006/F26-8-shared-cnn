# Shared-parameter CNN learning across heterogeneous visual domains

**AI2002 Artificial Intelligence · FAST-NU Lahore · Fall 2026 · Group F26-8 (BSE-5A) · Track B: Research & Development**

Does **hard parameter sharing** (one ResNet50 trunk for two domains, after Lee, Eum & Kwon 2018) improve, keep or reduce
per-domain performance when the two domains are as different as **dermoscopy skin lesions** (HAM10000, 7 classes) and
**vehicle photos** (Kaggle "Vehicle Data Set", 4 classes)?

**Demo video:** https://drive.google.com/file/d/1mIK2LPTbm70ZqS2bpSc3pPH2FBf8TLNp/view?usp=sharing ·
**Final report:** [reports/F26-8_final_report.pdf](reports/F26-8_final_report.pdf) ·
**Model files:** [release v1.0](https://github.com/Saad-2006/F26-8-shared-cnn/releases/tag/v1.0)

| Experiment | Model | Parameters |
| --- | --- | --- |
| **A** (baseline) | two independent ImageNet-pretrained ResNet50s | 47,038,603 |
| **B** (shared) | one shared ResNet50 trunk + a domain-specific stem and head per domain | 23,540,107 (50.0%) |

## Results (held-out test set, used once)

| Domain | Metric | A | B | B − A | 95% CI (paired, grouped bootstrap) |
| --- | --- | --- | --- | --- | --- |
| Skin | macro-F1 | 77.0 | 69.8 | −7.3 | [−11.6, −3.1] |
| Skin | balanced accuracy | 79.0 | 73.2 | −5.9 | [−11.1, −0.9] |
| Vehicle | macro-F1 | 91.9 | 91.2 | −0.8 | [−1.8, +0.2] |
| Vehicle | balanced accuracy | 91.1 | 90.2 | −0.9 | [−2.0, +0.1] |

On vehicles B's overall difference is not statistically significant at half the parameters; on skin, sharing costs a
statistically real drop. H1 ("B ≥ A") holds for vehicles and is rejected for skin. (Phase 5 refines the vehicle result: without Bus, the one class where B wins, B is
about 1 point worse.) B's only cost advantage is memory (94 vs 188 MB of weights; same latency).

**Phase 5 (why, and is it reproducible?)**
- Every Phase 3/4 headline number and all 40,000 bootstrap draws are regenerated from the stored files; the reloaded
  checkpoints reproduce Phase 3's stored validation predictions (≥ 99.94% identical classes).
- One class with 15 test images (dermatofibroma) carries 59% of the skin gap, yet the skin verdict survives
  removing any single class (without df: −3.5 [−6.6, −0.4]).
- B's characteristic error: false alarms on the two most heavily weighted rare classes (df + vasc: 13 → 25 on validation,
  7 → 21 on test).
- Confirmed mechanism (validation images): B's shared BatchNorm statistics are a skin/vehicle blend (fitted skin share
  0.42 vs the training mix 0.42), and skin features fit them 4.0× worse than vehicle features.
- Failed prediction, reported as such: we expected the vehicle task to keep B's trunk closer to ImageNet, but all three trunks
  moved about equally (A-skin 13.1% · B 13.8% · A-vehicle 13.6%).

## Setup

```bash
git clone https://github.com/Saad-2006/F26-8-shared-cnn.git && cd F26-8-shared-cnn
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Model files.** The three trained checkpoints (Phase 3, chosen by best validation macro-F1) are attached to the
[GitHub release `v1.0`](https://github.com/Saad-2006/F26-8-shared-cnn/releases/tag/v1.0), because GitHub does not store
files over 100 MB in the repository itself. Put them in `models/`:

```bash
gh release download v1.0 --dir models      # or download them from the release page in a browser
```

| File | Model |
| --- | --- |
| `A_skin_best.pt` | Experiment A, skin ResNet50 |
| `A_vehicle_best.pt` | Experiment A, vehicle ResNet50 |
| `B_best.pt` | Experiment B, shared trunk with both stems and heads |

Each file holds `{"model": state_dict, "epoch": chosen epoch}`; `demo.py` shows how to load them.

## Usage

**Web app (CPU):** a sketchbook-style site with three parts: a cover with the team and headline results, the
final report as a flip book (page turns, section index, magnifying loupe), and a model lab where you upload an image
or pick a sample, choose skin or vehicle, and see A's and B's predictions side by side with an agree/disagree stamp.
```bash
python app.py        # opens http://127.0.0.1:8000 in your browser; Ctrl+C to stop
```

**Command-line demo (CPU, a few seconds):** A and B side by side on the sample images in `demo/samples/`. These are **validation**
images; the test set was used exactly once, in Phase 4, and is never shown to the models again.
```bash
python demo.py                                     # all samples
python demo.py path/to/photo.jpg --domain vehicle  # your own image (domain: skin or vehicle)
```
The sample `skin_nv_ISIC_0030035.jpg` shows B's characteristic error from Phase 5: a false alarm on a rare,
heavily weighted class (vasc) where A is right.

**Check the reported numbers in seconds (no GPU, no images):**
```bash
python tools/verify_results.py      # re-derives the test scores and all 40,000 bootstrap draws; exit code 0 = all match
```

## Reproduce from scratch

**Re-run the pipeline on Kaggle** (GPU T4, inputs attached via *Add Input*; every notebook finds its inputs by file name):

| Step | Notebook | Inputs | Produces | Time |
| --- | --- | --- | --- | --- |
| 1 | `notebooks/1_data_setup.ipynb` | `kmader/skin-cancer-mnist-ham10000`, `iamsandeepprasad/vehicle-data-set` | cleaned, leak-free 70/15/15 splits (grouped by lesion / near-duplicate group), class weights | ~10 min |
| 2 | `notebooks/2_training.ipynb` | step 1 + its outputs as a dataset | A and B checkpoints, training log, validation predictions | ~45 min |
| 3 | `notebooks/3_evaluation.ipynb` | step 2's output | one-time test evaluation, bootstrap, bias, robustness, cost | ~7 min |
| 4 | `notebooks/4_analysis.ipynb` | steps 2 and 3 outputs (Internet on) | audit, error decomposition, mechanism measurements | ~10 min |

Each notebook has a `QUICK = True` dry run (minutes) before the real run. Seeds are fixed (42) everywhere; training uses
identical batches for A and B. GPU arithmetic is not bit-identical between runs, so a re-trained model can differ in the last
digits; the stored predictions in `results/` are the ones every report number was computed from.
`generators/` holds the Python scripts that generate notebooks 2–4 (the step 1 generator was not kept; edit that notebook directly).

## Repository map

```
app.py       web app server: report flip book + model lab (needs models/)
web/         the web app's page, style, script and rendered report pages
demo.py      the same comparison on the command line
demo/        sample validation images
notebooks/   executed Kaggle notebooks, one per phase (outputs included)
generators/  scripts that build notebooks 2-4
results/     every stored output the reports quote (splits, logs, predictions, bootstrap draws, generated numbers, figures)
reports/     the final report (PDF + LaTeX source) and the submitted phase reports
tools/       verify_results.py
```

## Data

Images are not redistributed, apart from the few demo samples (with credit, as both licences allow). HAM10000 (Tschandl et al., *Scientific Data* 2018) is CC BY-NC 4.0; the vehicle data set was
uploaded to Kaggle as CC0 without further documentation. We use 4 of its 17 classes (Bus, Car, Motorcycle, Truck).

## Team

Saad Mehmood (lead, 24L-3050) · Suleman Ahmad (24L-3072) · Ahmad Akhtar (24L-3031) · Hanzala Siddique (24L-3054) ·
M. Moiz Dil (24L-3011). Course instructor: Dr. Hajra Waheed.
