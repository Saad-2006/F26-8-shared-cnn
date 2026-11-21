"""Web interface: compare Experiment A (two separate ResNet50s) and B (one shared trunk) on any image.

    python app.py          # then open the address it prints (http://127.0.0.1:7860)

Needs the three checkpoints in models/ (see README). Runs on a CPU.
"""
import json

import gradio as gr
import torch

from demo import CLASSES, ROOT, SharedResNet, independent_resnet50, load, transform

NAMES = {"akiec": "Actinic keratosis (akiec)", "bcc": "Basal cell carcinoma (bcc)",
         "bkl": "Benign keratosis (bkl)", "df": "Dermatofibroma (df)", "mel": "Melanoma (mel)",
         "nv": "Mole / melanocytic nevus (nv)", "vasc": "Vascular lesion (vasc)"}

model_a = {d: load(independent_resnet50(d), f"A_{d}_best.pt") for d in CLASSES}
model_b = load(SharedResNet(), "B_best.pt")


def classify(image, domain):
    if image is None:
        return None, None, ""
    domain = domain.lower()
    x = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        prob_a = model_a[domain](x).softmax(dim=1)[0].tolist()
        prob_b = model_b(x, domain).softmax(dim=1)[0].tolist()
    names = [NAMES.get(c, c) for c in CLASSES[domain]]
    top_a, top_b = names[prob_a.index(max(prob_a))], names[prob_b.index(max(prob_b))]
    if top_a == top_b:
        verdict = f"### ✅ Both models agree: **{top_a}**"
    else:
        verdict = f"### ⚠️ The models disagree: A says **{top_a}**, B says **{top_b}**"
    return dict(zip(names, prob_a)), dict(zip(names, prob_b)), verdict


params_a = sum(p.numel() for d in CLASSES for p in model_a[d].parameters())
params_b = sum(p.numel() for p in model_b.parameters())

# Sample images are named <domain>_<true label>_<id>.jpg (validation images, never test images)
samples = sorted((ROOT / "demo/samples").glob("*.jpg"))
examples = [[str(p), p.name.split("_")[0].capitalize()] for p in samples]
example_labels = [f"{p.name.split('_')[0]}: {p.name.split('_')[1]}" for p in samples]

# Results table, read from the stored Phase 4 output (never typed by hand)
n4 = json.loads((ROOT / "results/phase4/numbers_phase4.json").read_text())


def v(key):
    return str(n4[key]).replace("$+$", "+").replace("$-$", "−").replace("{,}", ",")


ABOUT = f"""
## Does sharing one network between two very different image domains cost accuracy?

**Experiment A** trains two separate ResNet50s, one for skin lesions and one for vehicles.
**Experiment B** shares one ResNet50 trunk between both domains and keeps only a small input stem and
output head per domain: {params_b / 1e6:.1f} M parameters instead of {params_a / 1e6:.1f} M.

| Test set (used once) | A: separate | B: shared | B − A [95% interval] |
| --- | --- | --- | --- |
| Skin macro-F1 (%) | {v('tstASkinMacroF')} | {v('tstBSkinMacroF')} | {v('tstDSkinMacroF')} [{v('bootSkinMacroFLo')}, {v('bootSkinMacroFHi')}] |
| Vehicle macro-F1 (%) | {v('tstAVehMacroF')} | {v('tstBVehMacroF')} | {v('tstDVehMacroF')} [{v('bootVehMacroFLo')}, {v('bootVehMacroFHi')}] |
| Weights in memory (MB) | {v('weightsMbA')} | {v('weightsMbB')} | |

**In short:** sharing is nearly free for vehicles but costs skin accuracy. B's typical mistake is a false alarm on
rare skin classes (dermatofibroma, vascular lesions); the sample *skin: nv* `ISIC_0030035` shows one.
The cause we confirmed: B's shared BatchNorm layers store statistics that are a skin/vehicle blend, which
fit skin images worse.

*Group F26-8, AI2002 Artificial Intelligence, FAST-NU Lahore, Fall 2026. Full details in the final report.*
"""

with gr.Blocks(title="F26-8 Shared-CNN demo", theme=gr.themes.Soft()) as app:
    gr.Markdown("# Shared vs separate CNNs: skin lesions and vehicles\n"
                "Upload an image or pick a sample, choose its domain, and compare the two models.")
    with gr.Tab("Try it"):
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Image", height=300)
                domain = gr.Radio(["Skin", "Vehicle"], value="Skin", label="Domain",
                                  info="The models need to be told the domain: each has a separate head per domain.")
                button = gr.Button("Classify", variant="primary")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                with gr.Row():
                    out_a = gr.Label(num_top_classes=4, label="A: separate ResNet50")
                    out_b = gr.Label(num_top_classes=4, label="B: shared trunk")
        gr.Examples(examples, inputs=[image, domain], outputs=[out_a, out_b, verdict], fn=classify,
                    run_on_click=True, example_labels=example_labels, label="Sample validation images")
        gr.Markdown("*Research prototype for a university project, **not a medical tool**. "
                    "Do not use it to diagnose skin conditions.*")
    with gr.Tab("About the project"):
        gr.Markdown(ABOUT)
        gr.Image(str(ROOT / "demo/architecture.png"), show_label=False, interactive=False)

    button.click(classify, inputs=[image, domain], outputs=[out_a, out_b, verdict])

if __name__ == "__main__":
    app.launch()
