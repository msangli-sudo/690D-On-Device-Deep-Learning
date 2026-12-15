"""EmbeddingGemma 2 (text+vision, audio off) on CPU with 4 threads: fp32 vs dynamic int8 (all Linear layers).
Speed per image and how much int8 changes the image vector / table answers. No pruning beyond audio-off.

    HF_HUB_OFFLINE=1 .venv-teacher/bin/python distill/eg_int8_speed.py --n 4
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--cfg", default="int8 weights+activations")
a = ap.parse_args()
torch.set_num_threads(a.threads)
paths = (ROOT / "distill/cache/teacher/test/paths.txt").read_text().split("\n")[:a.n]
imgs = [Image.open(p).convert("RGB") for p in paths]
objs = np.load(ROOT / "distill/tables/objects.npy")


def size_mb(m):
    return sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6


def bench(enc, label):
    enc.images(imgs[:1])  # warm-up
    t = time.time()
    v = np.concatenate([enc.images([im]) for im in imgs])
    s = (time.time() - t) / len(imgs)
    print(f"{label}: {s:.2f} s per image on {a.threads} CPU threads", flush=True)
    return v, s


enc = EmbeddingGemma2(device="cpu")
mod = enc.model
print(f"loaded (audio off): parameters {sum(p.numel() for p in mod.parameters())/1e6:.0f}M, "
      f"fp32 weights {size_mb(mod):.0f} MB", flush=True)
v32, s32 = bench(enc, "fp32")

import torchao.quantization as tq
from torchao.quantization import quantize_
cfgs = {"int8 weights+activations": lambda: tq.Int8DynamicActivationInt8WeightConfig(),
        "int8 weights only": lambda: tq.Int8WeightOnlyConfig(),
        "int4 weights only": lambda: tq.Int4WeightOnlyConfig(group_size=128),
        "int8 activations + int4 weights": lambda: tq.Int8DynamicActivationInt4WeightConfig(group_size=128)}
cfg_name = sys.argv[sys.argv.index("--cfg") + 1] if "--cfg" in sys.argv else "int8 weights+activations"
t = time.time()
quantize_(mod, cfgs[cfg_name]())
print(f"{cfg_name} (torchao) in {time.time()-t:.0f}s; weights now {size_mb(mod):.0f} MB", flush=True)
v8, s8 = bench(enc, cfg_name)
cos = (v32 * v8).sum(1)
same = ((v32 @ objs.T).argmax(1) == (v8 @ objs.T).argmax(1)).mean()
print(f"int8 vs fp32: cos {cos.mean():.4f} (min {cos.min():.4f}), same top object {same*100:.0f}% of {len(imgs)} photos")
print(f"speed-up {s32/s8:.2f}x")
