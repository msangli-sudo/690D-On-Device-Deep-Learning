"""How much of EmbeddingGemma 2 does our use case need? Patch-budget sweep + layer-skipping sweeps.

Reference = the full model's vectors for the same COCO test photos (from the teacher cache).
For each setting: cos to the full vector and "same answer" on ask.py's objects / colours / scenes tables,
plus the share of the full model's computation it still needs (counted from the architecture) and a Pi 3B+
estimate scaled from the full model's (~90 s per image, estimated from Mac CPU x the Mac->Pi ratio measured
for MobileCLIP).

    HF_HUB_OFFLINE=1 .venv-teacher/bin/python distill/eg_redundancy.py --n 40
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

PI_FULL_S = 90.0  # estimate for the full model on the Pi 3B+ (see results/distill.md)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

paths = (ROOT / "distill/cache/teacher/test/paths.txt").read_text().split("\n")[:a.n]
imgs = [Image.open(p).convert("RGB") for p in paths]
ref = np.concatenate([np.load(f)["full"].astype(np.float32)
                      for f in sorted((ROOT / "distill/cache/teacher/test").glob("shard_*.npz"))])[:a.n]
ref /= np.linalg.norm(ref, axis=1, keepdims=True)
tabs = {k: np.load(ROOT / f"distill/tables/{k}.npy") for k in ["objects", "colors", "scenes"]}

enc = EmbeddingGemma2()  # MPS, float32, audio off: exactly the teacher
st = enc.model
hf = st[0].model if hasattr(st[0], "model") else st[0].auto_model
vis_layers = hf.vision_tower.encoder.layers
lm_layers = hf.language_model.layers
proc = st[0].processor.image_processor
vc = hf.config.vision_config
print(f"vision layers {len(vis_layers)}, language layers {len(lm_layers)}, default soft tokens {proc.max_soft_tokens}",
      flush=True)


def layer_cost(layer):
    """(multiply-adds per token through its Linear layers, width of its attention queries)."""
    lin = [m for m in layer.modules() if isinstance(m, torch.nn.Linear)]
    q = [m.out_features for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear) and n.endswith("q_proj")]
    return sum(m.weight.numel() for m in lin), (q[0] if q else lin[0].out_features)


V_COST = [layer_cost(l) for l in vis_layers]
L_COST = [layer_cost(l) for l in lm_layers]


def cost(soft_tokens, skip_v=(), skip_l=()):
    """Multiply-adds per image: per-token Linear work + attention (2 * q_width * tokens^2) per kept layer."""
    pv = soft_tokens * vc.pooling_kernel_size ** 2  # vision patches
    pl = soft_tokens + 8                             # language tokens: image tokens + a few special ones
    v = sum(w * pv + 2 * q * pv * pv for i, (w, q) in enumerate(V_COST) if i not in skip_v)
    l = sum(w * pl + 2 * q * pl * pl for i, (w, q) in enumerate(L_COST) if i not in skip_l)
    return v + l


FULL = cost(280)
hooks = []


def skip(layers, idx):
    def hook(mod, args, kwargs, out):
        h = args[0] if args else kwargs["hidden_states"]
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    for i in idx:
        hooks.append(layers[i].register_forward_hook(hook, with_kwargs=True))


def clear():
    while hooks:
        hooks.pop().remove()


def run(label, soft=280, skip_v=(), skip_l=()):
    proc.max_soft_tokens = soft
    clear()
    skip(vis_layers, skip_v)
    skip(lm_layers, skip_l)
    t = time.time()
    v = np.concatenate([enc.images(imgs[i:i + a.batch]) for i in range(0, len(imgs), a.batch)])
    sec = (time.time() - t) / len(imgs)
    clear()
    proc.max_soft_tokens = 280
    r = {"label": label, "soft_tokens": soft, "skip_vision": list(skip_v), "skip_language": list(skip_l),
         "cos": float((v * ref).sum(1).mean()), "mac_gpu_s_per_img": round(sec, 3)}
    for k, E in tabs.items():
        r[f"same_{k}"] = float(((v @ E.T).argmax(1) == (ref @ E.T).argmax(1)).mean())
    share = cost(soft, skip_v, skip_l) / FULL
    r["compute_share"], r["pi_est_s"] = share, PI_FULL_S * share
    print(f"{label:38s} cos {r['cos']:.4f} | same obj {100*r['same_objects']:3.0f}% col {100*r['same_colors']:3.0f}%"
          f" scn {100*r['same_scenes']:3.0f}% | compute {100*share:5.1f}% -> Pi ~{r['pi_est_s']:5.1f} s", flush=True)
    return r


print(f"full model: {cost(280)/1e9:.0f} billion multiply-adds per image (vision {cost(280, skip_l=range(len(lm_layers)))/1e9:.0f})", flush=True)
rows = [run("full model (check: should be ~1.0)")]
for s in [140, 70]:  # the processor only accepts 70, 140, 280, 560, 1120
    rows.append(run(f"soft tokens {s}", soft=s))
imp_v = [(run(f"skip vision layer {i}", skip_v=[i])["cos"], i) for i in range(len(vis_layers))]
imp_l = [(run(f"skip language layer {i}", skip_l=[i])["cos"], i) for i in range(len(lm_layers))]
rows += []
order_v = [i for _, i in sorted(imp_v, reverse=True)]  # least important first (highest cos when skipped)
order_l = [i for _, i in sorted(imp_l, reverse=True)]
print("least important vision layers:", order_v[:8], " language:", order_l[:8], flush=True)
for k in [2, 4, 6, 8]:
    rows.append(run(f"skip {k} vision + {k} language", skip_v=order_v[:k], skip_l=order_l[:k]))
for s, k in [(140, 4), (70, 4), (70, 8)]:
    rows.append(run(f"{s} tokens + skip {k}+{k} layers", soft=s, skip_v=order_v[:k], skip_l=order_l[:k]))
out = {"n_photos": a.n, "rows": rows, "single_vision": {i: c for c, i in imp_v}, "single_language": {i: c for c, i in imp_l},
       "order_vision": order_v, "order_language": order_l}
(ROOT / "results/eg_redundancy.json").write_text(json.dumps(out, indent=1))
print("saved results/eg_redundancy.json")
