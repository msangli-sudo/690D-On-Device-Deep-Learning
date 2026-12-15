"""Distil the SigLIP teacher into a MobileNetV2 student that runs on the phone.

The student learns to put each photo where the teacher would put it in the shared image-text space, so
at runtime it can be compared with ANY word's text embedding (vocab.py). No class labels are used.

Three losses, all against teacher outputs cached by teacher_cache.py:
  1. global  : 1 - cos(student, teacher) for the whole frame
  2. vocab KD: KL between teacher and student softmax over the 687-word vocabulary (distils the part of
               the space we actually query, not just the direction)
  3. regions : 1 - cos per cell of a 3x3 grid. The student pools its own feature map into 3x3 cells and
               must match the teacher's embedding of the matching crop -> "what is on my left?"
               from one forward pass.

    python distill.py --cache <dir with train_full/ train_crops/> --alpha 1.0 --res 224 --out models/s224
"""
import argparse
import glob
import json
import pathlib
import time

import numpy as np
from PIL import Image

import keras
from keras import layers, ops
import tensorflow as tf

GRID = 3
DIM = 768


def load_cache(dirs):
    paths, full, cells, has = [], [], [], []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/shard_*.npz")):
            z = np.load(f, allow_pickle=False)
            n = len(z["paths"])
            paths += list(z["paths"])
            full.append(z["full"].astype(np.float32))
            if "cells" in z.files:
                cells.append(z["cells"].astype(np.float32))
                has.append(np.ones(n, np.float32))
            else:
                cells.append(np.zeros((n, GRID * GRID, DIM), np.float32))
                has.append(np.zeros(n, np.float32))
    return paths, np.concatenate(full), np.concatenate(cells), np.concatenate(has)


def image_array(paths, res, cache_file):
    """All photos squashed to res x res, uint8, memory-mapped so epochs don't re-decode JPEGs."""
    cache_file = pathlib.Path(cache_file)
    shape = (len(paths), res, res, 3)
    if cache_file.exists():
        arr = np.lib.format.open_memmap(cache_file, mode="r")
        if arr.shape == shape:
            return arr
    arr = np.lib.format.open_memmap(cache_file, mode="w+", dtype=np.uint8, shape=shape)
    for i, p in enumerate(paths):
        arr[i] = np.asarray(Image.open(p).convert("RGB").resize((res, res), Image.BILINEAR))
    arr.flush()
    return np.lib.format.open_memmap(cache_file, mode="r")


def region_pool_matrix(h, w, grid=GRID):
    """(grid*grid, h*w) averaging weights: cell k averages the feature-map positions that fall in it.
    A fixed matmul instead of an area-resize keeps the TFLite graph int8-friendly for any map size."""
    m = np.zeros((grid * grid, h * w), np.float32)
    for y in range(h):
        for x in range(w):
            # a position may straddle two cells; split its weight by overlap
            for r in range(grid):
                oy = max(0, min((y + 1) / h, (r + 1) / grid) - max(y / h, r / grid))
                for c in range(grid):
                    ox = max(0, min((x + 1) / w, (c + 1) / grid) - max(x / w, c / grid))
                    m[r * grid + c, y * w + x] += oy * ox
    return m / m.sum(1, keepdims=True)


def build_student(res, alpha, weights="imagenet"):
    inp = layers.Input((res, res, 3), name="rgb")  # 0..255
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
    base = keras.applications.MobileNetV2(input_shape=(res, res, 3), alpha=alpha, include_top=False,
                                          weights=weights)
    fmap = base(x)
    h, w, c = fmap.shape[1:]
    g = layers.GlobalAveragePooling2D()(fmap)
    g = layers.Dense(DIM, name="global_embed")(layers.Dropout(0.1)(g))
    flat = layers.Reshape((h * w, c))(fmap)
    pool = layers.Dense(GRID * GRID, use_bias=False, trainable=False, name="region_pool")
    cells = layers.Permute((2, 1))(pool(layers.Permute((2, 1))(flat)))  # (9, C)
    r = layers.Dense(DIM, name="region_embed")(cells)
    model = keras.Model(inp, [g, r], name=f"student_a{alpha}_r{res}")
    pool.set_weights([region_pool_matrix(h, w).T])
    return model


def _norm(v):
    return v / (ops.norm(v, axis=-1, keepdims=True) + 1e-6)


def make_losses(vocab_emb, kd_scale=50.0, kd_weight=1.0):
    V = ops.convert_to_tensor(vocab_emb.T)  # (768, W)

    def global_loss(t, s):
        t, s = _norm(t), _norm(s)
        cos = 1 - ops.sum(t * s, -1)
        pt = ops.softmax(ops.matmul(t, V) * kd_scale)
        log_ps = ops.log_softmax(ops.matmul(s, V) * kd_scale)
        kl = ops.sum(pt * (ops.log(pt + 1e-9) - log_ps), -1)
        return cos + kd_weight * kl

    def region_loss(y, s):  # y = (9, 769): teacher cell embedding + a "has crops" flag
        t, mask = _norm(y[..., :DIM]), y[:, 0, DIM]
        cos = 1 - ops.sum(t * _norm(s), -1)  # (B, 9)
        return ops.mean(cos, -1) * mask * 2.0  # x2: only ~1 in 5 photos has crop targets

    return global_loss, region_loss


class Batches(keras.utils.PyDataset):
    def __init__(self, imgs, full, cells, has, idx, batch, train, **kw):
        super().__init__(**kw)
        self.imgs, self.full, self.cells, self.has = imgs, full, cells, has
        self.idx, self.batch, self.train = np.array(idx), batch, train
        self.rng = np.random.default_rng(0)
        if train:
            self.rng.shuffle(self.idx)

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.batch))

    def on_epoch_end(self):
        if self.train:
            self.rng.shuffle(self.idx)

    def __getitem__(self, i):
        j = np.sort(self.idx[i * self.batch: (i + 1) * self.batch])
        x = self.imgs[j].astype(np.float32)
        cells = self.cells[j].reshape(len(j), GRID, GRID, DIM).copy()
        if self.train:
            flip = self.rng.random(len(j)) < 0.5
            x[flip] = x[flip, :, ::-1]
            cells[flip] = cells[flip, :, ::-1]  # mirror the grid: left cells become right cells
            x = np.clip(x * self.rng.uniform(0.8, 1.2, (len(j), 1, 1, 1)), 0, 255)  # exposure jitter
        flag = np.broadcast_to(self.has[j][:, None, None], (len(j), GRID * GRID, 1))
        y_cells = np.concatenate([cells.reshape(len(j), GRID * GRID, DIM), flag], -1)
        return x, (self.full[j], y_cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vocab", default="vocab/objects_emb.npy")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test on the first N photos")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths, full, cells, has = load_cache([f"{a.cache}/train_full", f"{a.cache}/train_crops"])
    if a.limit:
        keep = np.r_[np.arange(min(a.limit, len(paths)))]
        paths, full, cells, has = [paths[i] for i in keep], full[keep], cells[keep], has[keep]
    print(f"{len(paths)} photos, {int(has.sum())} with 3x3 crop targets", flush=True)
    imgs = image_array(paths, a.res, f"{a.cache}/imgs_{a.res}_{len(paths)}.npy")

    rng = np.random.default_rng(0)
    order = rng.permutation(len(paths))
    n_val = max(64, len(paths) // 40)
    val, train = order[:n_val], order[n_val:]
    tr = Batches(imgs, full, cells, has, train, a.batch, True, workers=2)
    va = Batches(imgs, full, cells, has, val, a.batch, False)

    model = build_student(a.res, a.alpha)
    gl, rl = make_losses(np.load(a.vocab))
    steps = len(tr) * a.epochs
    sched = keras.optimizers.schedules.CosineDecay(a.lr * 0.05, steps, warmup_target=a.lr,
                                                   warmup_steps=len(tr) // 2)
    model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=1e-4), loss=[gl, rl])
    t0 = time.time()
    hist = model.fit(tr, validation_data=va, epochs=a.epochs, verbose=2)
    model.save(out / "student.keras")
    meta = {"alpha": a.alpha, "res": a.res, "photos": len(paths), "epochs": a.epochs,
            "train_minutes": round((time.time() - t0) / 60, 1), "params": model.count_params(),
            "history": {k: [round(float(v), 4) for v in vs] for k, vs in hist.history.items()}}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta)[:400])


if __name__ == "__main__":
    main()
