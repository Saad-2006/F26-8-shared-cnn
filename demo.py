"""Demo: classify images with Experiment A (two separate ResNet50s) and Experiment B (one shared trunk).

    python demo.py                              # the sample images in demo/samples/
    python demo.py my_photo.jpg --domain vehicle

Needs the three checkpoints in models/ (download them from the GitHub release). Runs on a CPU.
"""
import argparse
import copy
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from torchvision.models import resnet50

ROOT = Path(__file__).resolve().parent
CLASSES = {"skin": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
           "vehicle": ["Bus", "Car", "Motorcycle", "Truck"]}

# Same evaluation transform as every phase: shorter side 256 -> centre 224x224 -> ImageNet scale
transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                       T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def independent_resnet50(domain):
    # Experiment A: a normal ResNet50 with our own last layer
    model = resnet50(weights=None)
    model.fc = nn.Linear(2048, len(CLASSES[domain]))
    return model


class SharedResNet(nn.Module):
    # Experiment B: own stem per domain -> ONE shared trunk -> own head per domain (same layout as Phase 3)
    def __init__(self):
        super().__init__()
        base = resnet50(weights=None)
        stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.stems = nn.ModuleDict({d: copy.deepcopy(stem) for d in CLASSES})
        self.trunk = nn.Sequential(base.layer1, base.layer2, base.layer3, base.layer4, base.avgpool, nn.Flatten())
        self.heads = nn.ModuleDict({d: nn.Linear(2048, len(c)) for d, c in CLASSES.items()})

    def forward(self, x, domain):
        return self.heads[domain](self.trunk(self.stems[domain](x)))


def load(model, file_name):
    state = torch.load(ROOT / "models" / file_name, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval()


def predict(logits, domain):
    probs = logits.softmax(dim=1)[0]
    i = int(probs.argmax())
    return f"{CLASSES[domain][i]} ({probs[i]:.0%})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="one image; leave out to run the samples")
    parser.add_argument("--domain", choices=list(CLASSES), help="skin or vehicle (needed with an image)")
    args = parser.parse_args()

    if args.image:
        assert args.domain, "give --domain skin or --domain vehicle"
        jobs = [(Path(args.image), args.domain, "?")]
    else:
        # sample names are <domain>_<true label>_<id>.jpg
        jobs = [(p, p.name.split("_")[0], p.name.split("_")[1]) for p in sorted((ROOT / "demo/samples").glob("*.jpg"))]

    model_a = {d: load(independent_resnet50(d), f"A_{d}_best.pt") for d in CLASSES}
    model_b = load(SharedResNet(), "B_best.pt")

    print(f"{'image':<34}{'true':<12}{'A (separate)':<20}{'B (shared)':<20}")
    with torch.no_grad():
        for path, domain, true in jobs:
            x = transform(Image.open(path).convert("RGB")).unsqueeze(0)
            print(f"{path.name:<34}{true:<12}{predict(model_a[domain](x), domain):<20}"
                  f"{predict(model_b(x, domain), domain):<20}")


if __name__ == "__main__":
    main()
