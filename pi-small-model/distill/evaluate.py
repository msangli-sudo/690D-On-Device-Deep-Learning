"""Does the student give ask.py's answers? Held-out COCO test photos (never trained on). Runs in .venv-student.

"ask.py's answer" = EmbeddingGemma 2 on the original photo at 768-d against ask.py's table vectors.
For each model:
  * cos(student, teacher) in the student's D
  * OBJECT / COLOR / SCENE: top-1 agreement, and "ask.py's answer is in the student's top 3"
  * YESNO: ask.py's rule  yes  <=>  score(asked thing) >= best object score - delta.
    Asked things per photo: ask.py's top 5 objects (hard, often near the margin) + 5 random objects.
    The teacher uses delta = 0.02 (ask.py); the student's delta is refitted on val photos.

    .venv-student/bin/python distill/evaluate.py models/a035_r96_d256 [more model dirs or .tflite files]
    .venv-student/bin/python distill/evaluate.py --teacher-only        # truncation cost of the teacher alone
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from train import ROOT, TABLE_NAMES, load_pixels, load_tables, load_teacher, unit

TEACHER_DELTA = 0.02  # ask.py YESNO_DELTA


def yesno_questions(t768, objs768, n_rand=5, seed=0):
    """(photo index, asked object index) pairs: ask.py's top 5 objects + n_rand random ones."""
    rng = np.random.default_rng(seed)
    top = np.argsort(-(t768 @ objs768.T), 1)[:, :5]
    pairs = [(i, j) for i in range(len(t768)) for j in top[i]]
    pairs += [(i, int(j)) for i in range(len(t768)) for j in rng.integers(0, len(objs768), n_rand)]
    return np.array(pairs)


def yes(v, objs, pairs, delta):
    s = v @ objs.T
    return s[pairs[:, 0], pairs[:, 1]] >= s.max(1)[pairs[:, 0]] - delta


def fit_delta(sv, tv768, objs_d, objs768):
    """Student YESNO margin that best reproduces ask.py's yes/no on val photos."""
    pairs = yesno_questions(tv768, objs768, seed=1)
    want = yes(tv768, objs768, pairs, TEACHER_DELTA)
    grid = np.round(np.arange(0.0, 0.0801, 0.0025), 4)
    acc = [(yes(sv, objs_d, pairs, d) == want).mean() for d in grid]
    return float(grid[int(np.argmax(acc))])


def metrics(s, t_d, t768, tables_d, tables768, delta):
    s = unit(s)
    r = {"cos": float((s * t_d).sum(1).mean())}
    for k in TABLE_NAMES:
        want = (t768 @ tables768[k].T).argmax(1)
        ss = s @ tables_d[k].T
        r[f"{k}_top1"] = float((ss.argmax(1) == want).mean())
        r[f"{k}_top3"] = float((np.argsort(-ss, 1)[:, :3] == want[:, None]).any(1).mean())
    pairs = yesno_questions(t768, tables768["objects"])
    want = yes(t768, tables768["objects"], pairs, TEACHER_DELTA)
    got = yes(s, tables_d["objects"], pairs, delta)
    r["yesno_agree"] = float((got == want).mean())
    r["yesno_agree_when_askpy_yes"] = float((got[want]).mean())
    r["yesno_agree_when_askpy_no"] = float((~got[~want]).mean())
    r["yesno_delta"] = delta
    return r


class Predictor:
    """Keras model dir (student.keras) or a .tflite file; returns raw output vectors."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        if self.path.suffix == ".tflite":
            import tensorflow as tf
            self.it = tf.lite.Interpreter(model_path=str(self.path), num_threads=4)
            self.it.allocate_tensors()
            self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
            self.res, self.dim = self.inp["shape"][1], self.out["shape"][-1]
        else:
            import keras
            from train import make_loss  # noqa: F401  (custom loss is not needed for inference)
            self.model = keras.models.load_model(self.path / "student.keras", compile=False)
            self.res, self.dim = self.model.input_shape[1], self.model.output_shape[-1]

    def __call__(self, x):
        if self.path.suffix != ".tflite":
            return self.model.predict(np.asarray(x, np.float32), batch_size=256, verbose=0)
        out = []
        for img in x:
            self.it.set_tensor(self.inp["index"], np.asarray(img, self.inp["dtype"])[None])
            self.it.invoke()
            o = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
            if self.out["dtype"] != np.float32:
                sc, zp = self.out["quantization"]
                o = (o - zp) * sc
            out.append(o)
        return np.stack(out)


def evaluate(pred, split="test"):
    t_d, t768 = load_teacher(split, pred.dim)
    tv_d, tv768 = load_teacher("val", pred.dim)
    tables_d, tables768 = load_tables(pred.dim), load_tables(768)
    sv = unit(pred(load_pixels("val", pred.res, len(tv_d))))
    delta = fit_delta(sv, tv768, tables_d["objects"], tables768["objects"])
    s = pred(load_pixels(split, pred.res, len(t_d)))
    return metrics(s, t_d, t768, tables_d, tables768, delta)


def teacher_only(dims=(768, 512, 256, 128)):
    """The teacher's own vectors truncated to D: what Matryoshka truncation alone costs."""
    rows = {}
    for d in dims:
        t_d, t768 = load_teacher("test", d)
        tv_d, tv768 = load_teacher("val", d)
        tables_d, tables768 = load_tables(d), load_tables(768)
        delta = TEACHER_DELTA if d == 768 else fit_delta(tv_d, tv768, tables_d["objects"], tables768["objects"])
        rows[f"teacher_d{d}"] = metrics(t_d, t_d, t768, tables_d, tables768, delta)
    return rows


def show(name, r):
    print(f"{name}: cos {r['cos']:.3f} | objects {r['objects_top1']:.3f} (top3 {r['objects_top3']:.3f}) | "
          f"colours {r['colors_top1']:.3f} (top3 {r['colors_top3']:.3f}) | scenes {r['scenes_top1']:.3f} "
          f"(top3 {r['scenes_top3']:.3f}) | yes/no {r['yesno_agree']:.3f} (delta {r['yesno_delta']})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--teacher-only", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="append results to this JSON file")
    a = ap.parse_args()
    results = {}
    if a.teacher_only:
        results.update(teacher_only())
    for m in a.models:
        results[m] = evaluate(Predictor(ROOT / m if not pathlib.Path(m).is_absolute() else m), a.split)
    for k, r in results.items():
        show(k, r)
    if a.out:
        f = ROOT / a.out
        old = json.loads(f.read_text()) if f.exists() else {}
        old.update(results)
        f.write_text(json.dumps(old, indent=1))
