"""Build everything the Pi needs to run ask.py's small branch with MobileCLIP2-S0 instead of EmbeddingGemma 2.

pi/bundle.npz   : answer tables (ask.py's prompts), question-type prototypes (ask.py's TYPE_EXAMPLES),
                  YESNO margin refitted for MobileCLIP on COCO val photos
pi/eval_set.npz : N held-out COCO test photos (resize 256 + centre crop, uint8) with
                  * true labels for the 6 COCO-sample categories (present? + main object = largest area)
                  * ask.py's answers (EmbeddingGemma 2, from the teacher cache) for objects / colours / scenes
                  * EmbeddingGemma 2's own scores on the same true-label tests (for a fair comparison)

    .venv-clip/bin/python clip/build_pi_bundle.py --n 300
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pi"))
from ask import SMALL, TYPE_EXAMPLES, YESNO_DELTA  # the exact type examples / margin ask.py uses
from clip_tokenizer import Tokenizer
from pi_common import COCO6, TEMPLATES, YESNO_Q, frame_256, yesno_answer

ANN = ROOT / "data/coco_sample/coco_sample/annotations/train_sample.json"
TEACH = ROOT / "distill/cache/teacher"
EG_TABLES = ROOT / "distill/tables"


def read_table(name):
    return [l.strip() for l in (ROOT / "tables" / f"{name}.txt").read_text().splitlines() if l.strip()]


def coco_labels(paths):
    """present (N,5) bool and main (N,) index of the largest-area category, -1 if none of the 6."""
    d = json.loads(ANN.read_text())
    cat = {c["id"]: c["name"] for c in d["categories"]}
    fid = {im["file_name"]: im["id"] for im in d["images"]}
    area = {}
    for a in d["annotations"]:
        if cat[a["category_id"]] not in COCO6:
            continue  # vase: not in ask.py's objects table, so no model can answer it
        k = (a["image_id"], COCO6.index(cat[a["category_id"]]))
        area[k] = area.get(k, 0) + a["bbox"][2] * a["bbox"][3]
    present = np.zeros((len(paths), len(COCO6)), bool)
    main = -np.ones(len(paths), int)
    for i, p in enumerate(paths):
        a = np.array([area.get((fid[Path(p).name], j), 0) for j in range(len(COCO6))])
        present[i] = a > 0
        if a.max() > 0:
            main[i] = int(a.argmax())
    return present, main


def teacher(split):
    files = sorted(f for f in (TEACH / split).glob("shard_*.npz") if ".tmp" not in f.name)
    v = np.concatenate([np.load(f)["full"].astype(np.float32) for f in files])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=300)
    a = ap.parse_args()
    tok = Tokenizer()
    st = ort.InferenceSession(str(ROOT / "models/clip/text_fp32.onnx"), providers=["CPUExecutionProvider"])
    si = ort.InferenceSession(str(ROOT / "models/clip/image_fp32.onnx"), providers=["CPUExecutionProvider"])
    text = lambda ts: np.concatenate([st.run(None, {"ids": tok([t])})[0] for t in ts])
    image = lambda frames: np.concatenate([si.run(None, {"rgb": f[None]})[0] for f in frames])

    # --- tables + type prototypes, exactly ask.py's prompts and examples
    names = {k: read_table(k) for k in ["objects", "colors", "scenes"]}
    vecs = {k: text([TEMPLATES[k].format(x) for x in names[k]]) for k in names}
    types = list(TYPE_EXAMPLES)
    protos = []
    for t in types:
        m = text(TYPE_EXAMPLES[t]).mean(0)
        protos.append(m / np.linalg.norm(m))
    protos = np.stack(protos)
    print("tables:", {k: v.shape for k, v in vecs.items()}, "types:", protos.shape)

    # --- YESNO margin for MobileCLIP, fitted on COCO val photos with true labels
    val_paths = (TEACH / "val/paths.txt").read_text().split("\n")[:a.n_val]
    vp, _ = coco_labels(val_paths)
    vf = np.stack([frame_256(Image.open(p)) for p in val_paths])
    vv = image(vf)
    asked = text([TEMPLATES["objects"].format(YESNO_Q[c]) for c in COCO6])
    grid = np.round(np.arange(-0.02, 0.2001, 0.0025), 4)

    def bal_acc(v, obj_vecs, ask_vecs, present, delta):
        say = yesno_answer(v, obj_vecs, ask_vecs, delta)  # (N, 6)
        return 0.5 * (say[present].mean() + (~say[~present]).mean())

    accs = [bal_acc(vv, vecs["objects"], asked, vp, d) for d in grid]
    delta = float(grid[int(np.argmax(accs))])
    print(f"MobileCLIP YESNO delta fitted on {len(val_paths)} val photos: {delta} (balanced acc {max(accs):.3f}); "
          f"ask.py's EmbeddingGemma 2 value is {YESNO_DELTA}")

    np.savez(ROOT / "pi/bundle.npz",
             objects=vecs["objects"], colors=vecs["colors"], scenes=vecs["scenes"],
             objects_names=np.array(names["objects"]), colors_names=np.array(names["colors"]),
             scenes_names=np.array(names["scenes"]), type_protos=protos, type_names=np.array(types),
             small_types=np.array(sorted(SMALL)), yesno_delta=np.float32(delta))

    # --- eval set: held-out COCO test photos
    test_paths = (TEACH / "test/paths.txt").read_text().split("\n")[:a.n]
    present, main_obj = coco_labels(test_paths)
    frames = np.stack([frame_256(Image.open(p)) for p in test_paths])
    eg = teacher("test")[:a.n]
    eg_tab = {k: np.load(EG_TABLES / f"{k}.npy") for k in ["objects", "colors", "scenes"]}
    eg_ans = {k: (eg @ eg_tab[k].T).argmax(1) for k in eg_tab}
    # EmbeddingGemma 2 on the same true-label tests (its table rows for the 6 categories)
    eg_rows = [names["objects"].index(YESNO_Q[c]) for c in COCO6]
    eg_main = (eg @ eg_tab["objects"][eg_rows].T).argmax(1)
    m = main_obj >= 0
    eg_main_acc = float((eg_main[m] == main_obj[m]).mean())
    eg_yes = yesno_answer(eg, eg_tab["objects"], eg_tab["objects"][eg_rows], YESNO_DELTA)
    eg_yes_bal = float(0.5 * (eg_yes[present].mean() + (~eg_yes[~present]).mean()))
    # MobileCLIP on the Mac (fp32), so the Pi's numbers can be checked against it
    mv = image(frames)
    np.savez_compressed(ROOT / "pi/eval_set.npz", frames=frames, present=present, main=main_obj,
                        eg_objects=eg_ans["objects"], eg_colors=eg_ans["colors"], eg_scenes=eg_ans["scenes"],
                        eg_main_acc=eg_main_acc, eg_yesno_bal=eg_yes_bal, mac_image_vecs=mv)
    print(f"eval set: {a.n} photos, {int(m.sum())} with a main object among {COCO6}; "
          f"EmbeddingGemma 2 main-object acc {eg_main_acc:.3f}, yes/no balanced acc {eg_yes_bal:.3f}")
    print("saved pi/bundle.npz and pi/eval_set.npz")


if __name__ == "__main__":
    main()
