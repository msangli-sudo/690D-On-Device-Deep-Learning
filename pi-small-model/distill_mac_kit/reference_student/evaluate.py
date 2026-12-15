"""How good is the student compared with its teacher? All tests use objects/photos never trained on.

  1. Caltech-101 zero-shot: 101 object classes, 10 photos each, classified only by comparing the image
     embedding with the text embedding of "a photo of a <class>". Neither model saw these labels.
  2. Flowers zero-shot: 5 classes, all 3,670 photos.
  3. COCO held-out (1,000 indoor photos): agreement with the teacher's top word out of 687, and
     multi-object average precision for 6 annotated classes (chair, couch, tv, remote, book, vase).
  4. Where is it? For the 500 photos with crop targets: does the region with the highest score for an
     object fall in the same column (left / centre / right) as the annotated box? Chance = 33%.

    python evaluate.py --feats feats/a1.0_r224 --heads models/a1.0_r224 --cache cache --coco <train_sample.json>
"""
import argparse
import glob
import json
import pathlib
from collections import defaultdict

import numpy as np
from PIL import Image

import keras

V = pathlib.Path(__file__).parent / "vocab"


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def words(name):
    return [w for w in (V / f"{name}.txt").read_text().split("\n") if w], np.load(V / f"{name}_emb.npy")


def teacher(d):
    paths, full, cells = [], [], []
    for f in sorted(glob.glob(f"{d}/shard_*.npz")):
        z = np.load(f, allow_pickle=False)
        paths += [str(p) for p in z["paths"]]
        full.append(z["full"].astype(np.float32))
        if "cells" in z.files:
            cells.append(z["cells"].astype(np.float32))
    return paths, norm(np.concatenate(full)), (norm(np.concatenate(cells)) if cells else None)


class Student:
    def __init__(self, heads):
        self.g = keras.models.load_model(f"{heads}/global_head.keras", compile=False)
        r = pathlib.Path(heads) / "region_head.keras"
        self.r = keras.models.load_model(r, compile=False) if r.exists() else None

    def embed(self, feats):
        z = np.load(feats, allow_pickle=False)
        g = norm(self.g.predict(z["gap"].astype(np.float32), verbose=0, batch_size=512))
        cells = None
        if self.r is not None:
            c = z["cells"].astype(np.float32)
            x = np.concatenate([c, np.broadcast_to(z["gap"][:, None].astype(np.float32), c.shape)], -1)
            cells = norm(self.r.predict(x.reshape(-1, x.shape[-1]), verbose=0, batch_size=2048)
                         .reshape(len(c), 9, -1))
        return [str(p) for p in z["paths"]], g, cells


def zero_shot(emb, labels, txt):
    s = emb @ txt.T
    top5 = np.argsort(-s, 1)[:, :5]
    return {"top1": float((top5[:, 0] == labels).mean()), "top5": float((top5 == labels[:, None]).any(1).mean())}


def average_precision(scores, truth):
    o = np.argsort(-scores)
    t = truth[o]
    if t.sum() == 0:
        return float("nan")
    prec = np.cumsum(t) / np.arange(1, len(t) + 1)
    return float((prec * t).sum() / t.sum())


def coco_truth(ann_file, paths, classes):
    d = json.load(open(ann_file))
    cid = {c["id"]: classes.index(c["name"]) for c in d["categories"]}
    by_file = {im["file_name"]: im["id"] for im in d["images"]}
    boxes = defaultdict(list)
    for a in d["annotations"]:
        boxes[a["image_id"]].append((cid[a["category_id"]], a["bbox"]))
    present = np.zeros((len(paths), len(classes)), bool)
    cols = [defaultdict(set) for _ in paths]
    for i, p in enumerate(paths):
        w, h = Image.open(p).size
        for k, (x, y, bw, bh) in boxes[by_file[pathlib.Path(p).name]]:
            present[i, k] = True
            if bw * bh > 0.01 * w * h:  # ignore specks: a 1% box is too small to place
                cols[i][k].add(min(2, int(3 * (x + bw / 2) / w)))
    return present, cols


def column_accuracy(cells, cols, txt):
    hits = n = 0
    for i, objs in enumerate(cols):
        if cells is None or i >= len(cells):
            break
        s = (cells[i] @ txt.T).reshape(3, 3, -1).max(0)  # (3 columns, classes): best cell per column
        for k, truth in objs.items():
            n += 1
            hits += int(np.argmax(s[:, k]) in truth)
    return {"column_acc": hits / max(n, 1), "objects": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--coco", required=True, help="coco_sample/annotations/train_sample.json")
    ap.add_argument("--teacher", action="store_true", help="also score the teacher (same tests)")
    a = ap.parse_args()
    st = Student(a.heads)
    res = {"student": {}, "teacher": {}}

    names, txt = words("caltech101")
    paths, g, _ = st.embed(f"{a.feats}/caltech_eval.npz")
    dirs = sorted({pathlib.Path(p).parent.name for p in paths})
    lab = np.array([dirs.index(pathlib.Path(p).parent.name) for p in paths])
    assert len(dirs) == len(names)
    res["student"]["caltech101"] = zero_shot(g, lab, txt)
    if a.teacher:
        tp, tg, _ = teacher(f"{a.cache}/caltech")
        res["teacher"]["caltech101"] = zero_shot(tg, np.array([dirs.index(pathlib.Path(p).parent.name) for p in tp]), txt)

    _, txt = words("flowers5")
    paths, g, _ = st.embed(f"{a.feats}/flowers.npz")
    fl = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
    res["student"]["flowers5"] = zero_shot(g, np.array([fl.index(pathlib.Path(p).parent.name) for p in paths]), txt)

    _, vocab = words("objects")
    cls6, txt6 = words("coco6")
    paths, g, cells = st.embed(f"{a.feats}/eval_full.npz")
    tp, tg, _ = teacher(f"{a.cache}/eval_full")
    assert tp == paths
    present, cols = coco_truth(a.coco, paths, cls6)
    tv, sv = np.argsort(-(tg @ vocab.T), 1)[:, :5], np.argsort(-(g @ vocab.T), 1)[:, :5]
    res["student"]["coco_vs_teacher"] = {
        "cosine": float((g * tg).sum(1).mean()),
        "top1_agree_687": float((tv[:, 0] == sv[:, 0]).mean()),
        "teacher_top1_in_student_top5": float((sv == tv[:, :1]).any(1).mean())}
    for who, e in (("student", g), ("teacher", tg)):
        if who == "teacher" and not a.teacher:
            continue
        aps = [average_precision((e @ txt6.T)[:, k], present[:, k]) for k in range(len(cls6))]
        res[who]["coco6_mAP"] = float(np.nanmean(aps))
        res[who]["coco6_AP"] = dict(zip(cls6, [round(x, 3) for x in aps]))
    res["student"]["where"] = column_accuracy(cells, cols, txt6)
    if a.teacher:
        _, _, tcells = teacher(f"{a.cache}/eval_crops")
        res["teacher"]["where"] = column_accuracy(tcells, cols, txt6)
    print(json.dumps(res, indent=1))
    (pathlib.Path(a.heads) / "eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
