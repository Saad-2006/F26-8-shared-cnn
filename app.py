"""Web app: the final report as a sketchbook, and a lab to compare Experiment A and B on any image.

    python app.py          # then open http://127.0.0.1:8000

Needs the three checkpoints in models/ (see README). Runs on a CPU, nothing leaves the computer.
"""
import io
import json
import webbrowser

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

from demo import CLASSES, ROOT, SharedResNet, independent_resnet50, load, transform

model_a = {d: load(independent_resnet50(d), f"A_{d}_best.pt") for d in CLASSES}
model_b = load(SharedResNet(), "B_best.pt")
app = FastAPI()


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), domain: str = Form(...)):
    if domain not in CLASSES:
        raise HTTPException(400, "domain must be skin or vehicle")
    try:
        picture = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "this file is not an image")
    x = transform(picture).unsqueeze(0)
    with torch.no_grad():
        prob_a = model_a[domain](x).softmax(dim=1)[0].tolist()
        prob_b = model_b(x, domain).softmax(dim=1)[0].tolist()
    return {"classes": CLASSES[domain], "A": prob_a, "B": prob_b}


@app.get("/api/summary")
def summary():
    # Headline numbers, read from the stored Phase 4 output (never typed by hand)
    n4 = json.loads((ROOT / "results/phase4/numbers_phase4.json").read_text())
    clean = {k: str(v).replace("$+$", "+").replace("$-$", "−").replace("{,}", ",") for k, v in n4.items()}
    params = {"A": sum(p.numel() for d in CLASSES for p in model_a[d].parameters()),
              "B": sum(p.numel() for p in model_b.parameters())}
    samples = sorted(p.name for p in (ROOT / "demo/samples").glob("*.jpg"))
    return {"numbers": clean, "params": params, "samples": samples}


app.mount("/samples", StaticFiles(directory=ROOT / "demo/samples"), name="samples")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
