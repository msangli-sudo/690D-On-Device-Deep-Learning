"""Distil EmbeddingGemma 2's image vectors into a MobileNetV2 student (runs in .venv-student, CPU).

The student sees the whole frame squashed to res x res and must output the vector EmbeddingGemma 2 gives
the ORIGINAL photo, so its output can be compared with ask.py's text vectors on the phone.

Loss per photo (s = student vector, t = teacher vector, both truncated to D and re-normalised;
E_k = ask.py's table vectors for objects / colours / scenes, also truncated + re-normalised):
    (1 - cos(s, t))                                       point the same way
  + sum_k lam_k * KL( softmax(tau t E_k) || softmax(tau s E_k) )   rank each table the same way (argmax = answer)
  + lam_score * mean_k mean( (100 (centred s E_k - centred t E_k))^2 )  keep score gaps close (YESNO margin 0.02)

Only a horizontal flip at train time: it does not change the object, colour or scene, so the teacher's
target stays valid. No brightness/colour jitter (it would make the colour targets wrong).

    .venv-student/bin/python distill/train.py --alpha 0.35 --res 96 --dim 256 --out models/a035_r96_d256
"""
import argparse
import json
import pathlib
import time

import numpy as np
import keras
from keras import layers, ops

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "distill/cache"
TABLES = ROOT / "distill/tables"
TABLE_NAMES = ["objects", "colors", "scenes"]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def load_teacher(split, dim):
    files = sorted((CACHE / "teacher" / split).glob("shard_*.npz"))
    files = [f for f in files if ".tmp" not in f.name]
    v = np.concatenate([np.load(f)["full"].astype(np.float32) for f in files]) if files else np.zeros((0, 768))
    return unit(v[:, :dim]), unit(v)  # (truncated target, full 768 for "what ask.py says")


def load_tables(dim):
    return {k: unit(np.load(TABLES / f"{k}.npy")[:, :dim]) for k in TABLE_NAMES}


def load_pixels(split, res, n):
    return np.load(CACHE / "pixels" / f"{split}_{res}.npy", mmap_mode="r")[:n]


def build_student(res, alpha, dim, weights="imagenet", freeze_backbone=False, dropout=0.1):
    inp = layers.Input((res, res, 3), name="rgb")  # uint8 values 0..255 as float
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
    base = keras.applications.MobileNetV2(input_shape=(res, res, 3), alpha=alpha, include_top=False,
                                          weights=weights)
    base.trainable = not freeze_backbone
    fmap = base(x, training=False) if freeze_backbone else base(x)  # frozen: keep BatchNorm in inference mode
    g = layers.GlobalAveragePooling2D()(fmap)
    g = layers.Dropout(dropout)(g)
    out = layers.Dense(dim, name="embed")(g)
    return keras.Model(inp, out, name=f"student_a{alpha}_r{res}_d{dim}")


def make_loss(tables, tau, lam, lam_score):
    Es = [ops.convert_to_tensor(tables[k].T) for k in TABLE_NAMES]

    def norm(v):
        return v / (ops.norm(v, axis=-1, keepdims=True) + 1e-6)

    def loss(t, s):
        t, s = norm(t), norm(s)
        total = 1 - ops.sum(t * s, -1)
        score_err = 0.0
        for E, l in zip(Es, lam):
            st, ss = ops.matmul(t, E), ops.matmul(s, E)
            pt = ops.softmax(st * tau)
            kl = ops.sum(pt * (ops.log(pt + 1e-9) - ops.log_softmax(ss * tau)), -1)
            total = total + l * kl
            # ask.py only compares scores WITHIN a photo (argmax; asked vs best for YESNO), so match the scores
            # relative to each photo's mean; the overall level is irrelevant. Units of 0.01 (the YESNO scale).
            d = (ss - ops.mean(ss, -1, keepdims=True)) - (st - ops.mean(st, -1, keepdims=True))
            score_err = score_err + ops.mean(ops.square(100.0 * d), -1)
        return total + lam_score * score_err / len(Es)

    return loss


class Batches(keras.utils.PyDataset):
    def __init__(self, x, y, batch, train, seed=0, **kw):
        super().__init__(**kw)
        self.x, self.y, self.batch, self.train = x, y, batch, train
        self.idx = np.arange(len(x))
        self.rng = np.random.default_rng(seed)
        if train:
            self.rng.shuffle(self.idx)

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.batch))

    def on_epoch_end(self):
        if self.train:
            self.rng.shuffle(self.idx)

    def __getitem__(self, i):
        j = np.sort(self.idx[i * self.batch:(i + 1) * self.batch])
        x = np.asarray(self.x[j], dtype=np.float32)
        if self.train:
            flip = self.rng.random(len(j)) < 0.5
            x[flip] = x[flip, :, ::-1]
        return x, self.y[j]


def agreement(s, t768, tables768, tables_d):
    """Share of photos where the student's table answer equals ask.py's (teacher at 768 on full tables)."""
    s = unit(s)
    out = {}
    for k in TABLE_NAMES:
        teach = (t768 @ tables768[k].T).argmax(1)
        ss = s @ tables_d[k].T
        out[f"{k}_top1"] = float((ss.argmax(1) == teach).mean())
        out[f"{k}_top3"] = float((np.argsort(-ss, 1)[:, :3] == teach[:, None]).any(1).mean())
    return out


class AgreementCheckpoint(keras.callbacks.Callback):
    """Each epoch: val agreement with ask.py's answers; keep the epoch with the best mean top-1."""

    def __init__(self, xv, tv768, tables768, tables_d, path, log):
        super().__init__()
        self.xv, self.tv768, self.t768, self.td, self.path, self.log = xv, tv768, tables768, tables_d, path, log
        self.best = -1

    def on_epoch_end(self, epoch, logs=None):
        s = self.model.predict(np.asarray(self.xv, np.float32), batch_size=256, verbose=0)
        a = agreement(s, self.tv768, self.t768, self.td)
        a["mean_top1"] = float(np.mean([a[f"{k}_top1"] for k in TABLE_NAMES]))
        a["epoch"] = epoch + 1
        a["loss"], a["val_loss"] = float(logs.get("loss", 0)), float(logs.get("val_loss", 0))
        self.log.append(a)
        mark = ""
        if a["mean_top1"] > self.best:
            self.best = a["mean_top1"]
            self.model.save(self.path)
            mark = "  * saved"
        print(f"  epoch {epoch + 1}: loss {a['loss']:.4f} val {a['val_loss']:.4f} | objects {a['objects_top1']:.3f}"
              f" (top3 {a['objects_top3']:.3f}) colours {a['colors_top1']:.3f} scenes {a['scenes_top1']:.3f}{mark}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=50.0)
    ap.add_argument("--lam", type=float, nargs=3, default=[1.0, 1.0, 1.0], help="KL weight objects colours scenes")
    ap.add_argument("--lam-score", type=float, default=1.0)
    ap.add_argument("--freeze-backbone", action="store_true", help="baseline: train the head only")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training photos")
    ap.add_argument("--train-split", default="train", help="smoke tests only: e.g. train on 'test', check on 'val'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    keras.utils.set_random_seed(0)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    yt, _ = load_teacher(a.train_split, a.dim)
    if a.limit:
        yt = yt[:a.limit]
    xt = load_pixels(a.train_split, a.res, len(yt))
    yv, yv768 = load_teacher("val", a.dim)
    xv = load_pixels("val", a.res, len(yv))
    tables_d, tables768 = load_tables(a.dim), load_tables(768)
    print(f"train {len(yt)} photos, val {len(yv)}; alpha {a.alpha} res {a.res} D {a.dim}", flush=True)

    model = build_student(a.res, a.alpha, a.dim, freeze_backbone=a.freeze_backbone)
    tr = Batches(xt, yt, a.batch, True, workers=4, use_multiprocessing=False)
    va = Batches(xv, yv, a.batch, False)
    steps = len(tr) * a.epochs
    sched = keras.optimizers.schedules.CosineDecay(a.lr * 0.05, steps, warmup_target=a.lr,
                                                   warmup_steps=len(tr))
    model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=a.wd),
                  loss=make_loss(tables_d, a.tau, a.lam, a.lam_score))
    log = []
    cb = AgreementCheckpoint(xv, yv768, tables768, tables_d, out / "student.keras", log)
    t0 = time.time()
    model.fit(tr, validation_data=va, epochs=a.epochs, verbose=0, callbacks=[cb])
    best = max(log, key=lambda r: r["mean_top1"])
    meta = {**vars(a), "seed": 0, "train_photos": len(yt), "val_photos": len(yv),
            "params": int(model.count_params()), "train_minutes": round((time.time() - t0) / 60, 1),
            "best_epoch": best, "history": log}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"best epoch {best['epoch']}: objects {best['objects_top1']:.3f} colours {best['colors_top1']:.3f} "
          f"scenes {best['scenes_top1']:.3f} ({meta['train_minutes']} min)")


if __name__ == "__main__":
    main()
