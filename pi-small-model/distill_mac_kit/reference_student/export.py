"""Assemble backbone + heads into the phone model and quantise it to full int8 (post-training quantisation).

Output: student_int8.tflite with one input (1, R, R, 3) uint8 photo and two outputs:
  global  (1, 768)    -> compare with the word table (vocab/objects_emb.npy) for "what is this?"
  regions (1, 9, 768) -> the same per 3x3 cell for "what is on my left?" / "what's in front of me?"
Then re-runs the zero-shot tests through the int8 interpreter, so the size/accuracy trade-off is measured.

    python export.py --heads models/a1.0_r224 --alpha 1.0 --res 224 --calib train_full.txt --cache cache
"""
import argparse
import json
import pathlib
import time

import numpy as np
import tensorflow as tf
from PIL import Image

import keras
from keras import layers

from distill import region_pool_matrix
from evaluate import norm, words, zero_shot


def apply_mlp(head, x):
    """Re-apply a saved head's Dense layers to any tensor (so the region head runs on all 9 cells)."""
    for l in head.layers:
        if isinstance(l, layers.Dense):
            d = layers.Dense(l.units, activation=l.activation)
            x = d(x)
            d.set_weights(l.get_weights())
    return x


def assemble(heads, alpha, res):
    inp = layers.Input((res, res, 3), name="rgb")
    base = keras.applications.MobileNetV2(input_shape=(res, res, 3), alpha=alpha, include_top=False,
                                          weights="imagenet")
    fmap = base(layers.Rescaling(1 / 127.5, offset=-1)(inp))
    h, w, c = fmap.shape[1:]
    gap = layers.GlobalAveragePooling2D()(fmap)
    g = apply_mlp(keras.models.load_model(f"{heads}/global_head.keras", compile=False), gap)
    outs = [g]
    r = pathlib.Path(heads) / "region_head.keras"
    if r.exists():
        flat = layers.Reshape((h * w, c))(fmap)
        pool = layers.Dense(9, use_bias=False)
        cells = layers.Permute((2, 1))(pool(layers.Permute((2, 1))(flat)))
        pool.set_weights([region_pool_matrix(h, w).T])
        ctx = layers.RepeatVector(9)(gap)
        outs.append(apply_mlp(keras.models.load_model(r, compile=False), layers.Concatenate()([cells, ctx])))
    return keras.Model(inp, outs)


def load_img(p, res):
    return np.asarray(Image.open(p).convert("RGB").resize((res, res), Image.BILINEAR))


class Int8:
    def __init__(self, path):
        self.it = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.outs = sorted(self.it.get_output_details(), key=lambda d: len(d["shape"]))  # global first

    def __call__(self, rgb):
        self.it.set_tensor(self.inp["index"], rgb[None].astype(np.uint8))
        self.it.invoke()
        res = []
        for d in self.outs:
            s, z = d["quantization"]
            res.append((self.it.get_tensor(d["index"]).astype(np.float32) - z) * s)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--calib", required=True, help="list of training photos for int8 calibration")
    ap.add_argument("--cache", required=True, help="for caltech_eval.txt and flowers.txt")
    a = ap.parse_args()
    out = pathlib.Path(a.heads)

    model = assemble(a.heads, a.alpha, a.res)
    calib = [p for p in pathlib.Path(a.calib).read_text().split("\n") if p][:300]

    def rep():
        for p in calib:
            yield [load_img(p, a.res)[None].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    tfl = out / "student_int8.tflite"
    tfl.write_bytes(conv.convert())

    q = Int8(tfl)
    x = load_img(calib[0], a.res)
    for _ in range(5):
        q(x)
    t0 = time.time()
    for _ in range(30):
        q(x)
    ms = (time.time() - t0) / 30 * 1000

    res = {"int8_kb": round(tfl.stat().st_size / 1024), "params": model.count_params(),
           "cpu_ms_1thread_x86": round(ms, 1)}
    names, txt = words("caltech101")
    paths = [p for p in (pathlib.Path(a.cache) / "caltech_eval.txt").read_text().split("\n") if p]
    dirs = sorted({pathlib.Path(p).parent.name for p in paths})
    g = norm(np.concatenate([q(load_img(p, a.res))[0] for p in paths]))
    res["int8_caltech101"] = zero_shot(g, np.array([dirs.index(pathlib.Path(p).parent.name) for p in paths]), txt)
    _, txt = words("flowers5")
    fl = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
    paths = [p for p in (pathlib.Path(a.cache) / "flowers.txt").read_text().split("\n") if p]
    g = norm(np.concatenate([q(load_img(p, a.res))[0] for p in paths]))
    res["int8_flowers5"] = zero_shot(g, np.array([fl.index(pathlib.Path(p).parent.name) for p in paths]), txt)
    print(json.dumps(res, indent=1))
    (out / "int8.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
