"""Shrink every cached photo to the square the student sees (whole frame squashed, PIL bilinear), uint8.
Same order as the teacher cache's paths.txt. Runs in .venv-student (no torch needed).

    .venv-student/bin/python distill/prep_images.py --res 96 128
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEACH = ROOT / "distill/cache/teacher"
OUT = ROOT / "distill/cache/pixels"


def squash(args):
    p, res = args
    return np.asarray(Image.open(p).convert("RGB").resize((res, res), Image.BILINEAR))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="+", default=[96, 128])
    ap.add_argument("--splits", default="test,val,train")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(4) as pool:
        for s in a.splits.split(","):
            paths = (TEACH / s / "paths.txt").read_text().split("\n")
            for r in a.res:
                f = OUT / f"{s}_{r}.npy"
                if f.exists() and np.load(f, mmap_mode="r").shape[0] == len(paths):
                    continue
                arr = np.stack(pool.map(squash, [(p, r) for p in paths], chunksize=64))
                np.save(f, arr)
                print(f"{f.name}: {arr.shape}", flush=True)
