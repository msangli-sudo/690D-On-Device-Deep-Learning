"""MobileCLIP2-S0 image features for every cached photo (CPU, so the teacher keeps the GPU).
Saves distill/cache/features/mclip_{prep}_{split}.npz with pre (1024, before the final projection) and
emb (512, MobileCLIP's own unit embedding). prep: crop = shorter side 256 + centre crop (what the Pi does now),
squash = whole frame resized to 256x256 (the same field of view EmbeddingGemma 2 saw).

    .venv-clip/bin/python clip/extract_features.py --prep crop squash
"""
import argparse, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, open_clip
from PIL import Image
from timm.utils.model import reparameterize_model
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi"))
from pi_common import frame_256

ap = argparse.ArgumentParser()
ap.add_argument("--prep", nargs="+", default=["crop", "squash"])
ap.add_argument("--splits", default="test,val,train")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--device", default="mps")
a = ap.parse_args()
torch.set_num_threads(a.threads)
m, _, _ = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
m = reparameterize_model(m.eval()).to(a.device)
trunk = m.visual.trunk
OUT = ROOT / "distill/cache/features"
OUT.mkdir(parents=True, exist_ok=True)
prep = {"crop": frame_256, "squash": lambda im: np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR))}
pool = ThreadPoolExecutor(8)
for s in a.splits.split(","):
    paths = (ROOT / "distill/cache/teacher" / s / "paths.txt").read_text().split("\n")
    for p in a.prep:
        f = OUT / f"mclip_{p}_{s}.npz"
        if f.exists():
            continue
        pre, emb, t0 = [], [], time.time()
        for i in range(0, len(paths), 64):
            x = np.stack(list(pool.map(lambda q: prep[p](Image.open(q)), paths[i:i + 64])))
            with torch.no_grad():
                h = trunk.forward_head(trunk.forward_features(torch.from_numpy(x).to(a.device).permute(0, 3, 1, 2).float() / 255),
                                       pre_logits=True)
                e = trunk.head.fc(h)  # the 1024 -> 512 projection (m.visual.head is a pass-through)
            pre.append(h.cpu().numpy().astype(np.float16))
            emb.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16))
            if (i // 64) % 40 == 0:
                print(f"{s}/{p}: {i + len(x)}/{len(paths)}  {(i + len(x)) / (time.time() - t0):.0f} img/s", flush=True)
        np.savez(f, pre=np.concatenate(pre), emb=np.concatenate(emb))
        print(f"saved {f.name} in {time.time() - t0:.0f}s", flush=True)
