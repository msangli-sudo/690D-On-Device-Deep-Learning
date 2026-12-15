"""Shared bits for the teacher side (runs in .venv-teacher)."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COCO = DATA / "coco_sample/coco_sample/train_sample"
TABLES = ROOT / "distill/tables"
CACHE = ROOT / "distill/cache"
SEED = 0
N_TEST, N_VAL = 1000, 1000  # held out from COCO, never trained on


def coco_split():
    """Fixed split of the COCO sample: test / val / train (seed 0)."""
    paths = sorted(str(p) for p in COCO.glob("*.jpg"))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(paths))
    p = [paths[i] for i in order]
    return {"test": p[:N_TEST], "val": p[N_TEST:N_TEST + N_VAL], "train": p[N_TEST + N_VAL:]}


def load_tables():
    """Table vectors saved by embed_tables.py (exactly ask.py's vectors)."""
    out = {}
    for name in ["objects", "colors", "scenes"]:
        out[name] = (np.load(TABLES / f"{name}.npy"), (TABLES / f"{name}.txt").read_text().splitlines())
    return out
