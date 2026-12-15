"""Run the SigLIP teacher once over a list of photos and save its embeddings (the distillation targets).

For every photo: the whole frame squashed to 224x224 (what the student sees), and optionally the
3x3 grid of crops (targets for the student's per-region head). Saved in shards so training can start
before the run ends.

    python teacher_cache.py --list train.txt --out cache/train --crops --ckpt ... --spm ...
"""
import argparse
import pathlib
import time

import numpy as np
from PIL import Image

from siglip_teacher import SigLIP

GRID = 3


def load(path):
    return Image.open(path).convert("RGB")


def whole(img, size=224):
    return np.asarray(img.resize((size, size), Image.BILINEAR))


def crops(img, size=224, grid=GRID):
    """Row-major 3x3 cells: index = row * 3 + col (0 = top-left, 4 = centre, 8 = bottom-right)."""
    w, h = img.size
    out = []
    for r in range(grid):
        for c in range(grid):
            box = (c * w // grid, r * h // grid, (c + 1) * w // grid, (r + 1) * h // grid)
            out.append(np.asarray(img.crop(box).resize((size, size), Image.BILINEAR)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="text file, one image path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops", action="store_true")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm", required=True)
    ap.add_argument("--shard", type=int, default=256)
    a = ap.parse_args()

    paths = [p for p in pathlib.Path(a.list).read_text().split("\n") if p]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    teacher = SigLIP(a.ckpt, a.spm)
    t0 = time.time()
    for s in range(0, len(paths), a.shard):
        f = out / f"shard_{s // a.shard:04d}.npz"
        if f.exists():
            continue
        chunk = paths[s: s + a.shard]
        imgs = [load(p) for p in chunk]
        full = np.concatenate([teacher.embed_images(np.stack([whole(i) for i in imgs[j: j + 32]]))
                               for j in range(0, len(imgs), 32)])
        save = {"paths": np.array(chunk), "full": full.astype(np.float16)}
        if a.crops:
            cells = [c for i in imgs for c in crops(i)]
            reg = np.concatenate([teacher.embed_images(np.stack(cells[j: j + 36])) for j in range(0, len(cells), 36)])
            save["cells"] = reg.reshape(len(imgs), GRID * GRID, -1).astype(np.float16)
        np.savez(f, **save)
        done = min(s + a.shard, len(paths))
        print(f"{out.name}: {done}/{len(paths)} images, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
