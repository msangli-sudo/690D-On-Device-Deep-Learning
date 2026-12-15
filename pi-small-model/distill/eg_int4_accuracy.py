"""Accuracy of EmbeddingGemma 2 with 4-bit weights (simulated): every Linear weight rounded to symmetric
int4 per group of 128 inputs, then used in float. Measures how much 4-bit changes the image vectors/answers
(speed is unchanged by construction: this is the accuracy part only).

    HF_HUB_OFFLINE=1 .venv-teacher/bin/python distill/eg_int4_accuracy.py --n 12
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--bits", type=int, nargs="+", default=[8, 4])
ap.add_argument("--group", type=int, default=128)
a = ap.parse_args()
torch.set_num_threads(8)
paths = (ROOT / "distill/cache/teacher/test/paths.txt").read_text().split("\n")[:a.n]
imgs = [Image.open(p).convert("RGB") for p in paths]
tabs = {k: np.load(ROOT / f"distill/tables/{k}.npy") for k in ["objects", "colors", "scenes"]}
enc = EmbeddingGemma2(device="cpu")
lin = [m for m in enc.model.modules() if isinstance(m, torch.nn.Linear)]
orig = [m.weight.data.clone() for m in lin]
print(f"{len(lin)} Linear layers, {sum(w.numel() for w in orig)/1e6:.0f}M weights", flush=True)
ref = np.concatenate([enc.images([im]) for im in imgs])


def fake_quant(w, bits, g):
    q = 2 ** (bits - 1) - 1
    o, i = w.shape
    pad = (-i) % g
    x = torch.nn.functional.pad(w, (0, pad)).view(o, -1, g)
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / q
    return (torch.round(x / s).clamp(-q - 1, q) * s).view(o, -1)[:, :i]


for b in a.bits:
    for m, w in zip(lin, orig):
        m.weight.data = fake_quant(w, b, a.group)
    v = np.concatenate([enc.images([im]) for im in imgs])
    cos = (v * ref).sum(1)
    same = {k: float(((v @ E.T).argmax(1) == (ref @ E.T).argmax(1)).mean()) for k, E in tabs.items()}
    print(f"int{b} weights (group {a.group}): cos {cos.mean():.4f} (min {cos.min():.4f}); same answer as fp32 - "
          + ", ".join(f"{k} {100*s:.0f}%" for k, s in same.items()) + f" ({a.n} photos)", flush=True)
