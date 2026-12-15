"""Train the Pi's small question classifier on VQA v2 weak labels (distill/qclf_data.py), quantise it to int8,
pick the small-branch threshold on VQA val, and test it on our hand-written question sets (never trained on).

    .venv-teacher/bin/python distill/train_qclf.py [--model linear|mlp] [--hidden 64] [--target 0.95]
Writes pi/qclf.npz (what the Pi loads) and models/qclf_meta.json.
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi"))
sys.path.insert(0, str(ROOT))
from qclf import TYPES, SMALL, features, QuestionClassifier  # noqa: E402
from pi_common import asked_thing  # noqa: E402
from knowledge_qs import KNOWLEDGE, IDENTITY  # noqa: E402
from question_test import FRESH  # noqa: E402
from qclf_data import load_pi_vocab, singular  # noqa: E402

HELDOUT = {  # copy of pi/pi_eval.HELDOUT (pi_eval imports onnx-only modules)
    "OBJECT": ["what's this thing", "what am I holding", "can you tell me what this is", "what object is this",
               "what's in front of me right now", "name this item"],
    "YESNO": ["is this a chair", "is that a cup", "are those books", "is there a television", "is this a plant",
              "is it a remote"],
    "COLOR": ["what colour is the chair", "which colour is this thing", "what color are these",
              "tell me the colour", "what's the color of that", "is it red or blue"],
    "SCENE": ["what room is this", "where am I right now", "what kind of place is this", "am I in a kitchen",
              "describe where I am", "what is this place"],
    "COUNT": ["how many chairs are there", "count the books", "how many people", "how many things are on the table",
              "number of cups", "how many windows can you see"],
    "READ": ["read the label", "what does this say", "what's written on the box", "read the text for me",
             "what does the screen show", "what's the title of this book"],
    "REASON": ["why is the light on", "what can I cook with this", "is this safe to touch", "what should I do next",
               "how does this work", "why is it here"],
}


def seed_examples():
    """ask.py's TYPE_EXAMPLES (41 questions written for the laptop pipeline). Not in any test set."""
    src = (ROOT / "ask.py").read_text()
    ns = {}
    exec(src[src.index("TYPE_EXAMPLES = {"):src.index("SMALL = {")], ns)
    return [(q, t) for t, qs in ns["TYPE_EXAMPLES"].items() for q in qs]


def load(split):
    return [json.loads(l) for l in open(ROOT / f"data/vqa/qclf_{split}.jsonl")]


def matrix(qs, index):
    rows, cols = [], []
    for i, q in enumerate(qs):
        js = sorted({index[f] for f in features(q) if f in index})
        rows += [i] * len(js)
        cols += js
    x = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(qs), len(index)))
    n = np.sqrt(np.asarray(x.sum(1)).ravel()).clip(1, None)
    return sparse.diags(1 / n) @ x


def quantise(w):
    s = np.abs(w).max(1) / 127 + 1e-12
    return np.round(w / s[:, None]).astype(np.int8), s.astype(np.float32)


def route(clf, q, known):
    t, _ = clf.classify(q)
    if t not in SMALL:
        return t, "BIG"
    if t == "YESNO":
        th = asked_thing(q)
        if len(th.split()) > 3 or singular(th, known) is None:
            return t, "BIG"
    return t, "SMALL"


def hand_tests(clf, known):
    out = {}
    for name, qs in [("original 42", HELDOUT), ("fresh 42", FRESH)]:
        n = exact = right = hard_kept = easy_sent = 0
        errs = []
        for want, lst in qs.items():
            for q in lst:
                t, r = route(clf, q, known)
                n += 1
                exact += t == want
                small = want in SMALL
                right += (r == "SMALL") == small
                hard_kept += (not small) and r == "SMALL"
                easy_sent += small and r == "BIG"
                if t != want:
                    errs.append(f"{q} ({want} -> {t}, {r})")
        out[name] = {"exact": exact / n, "route": right / n, "hard_kept": hard_kept, "easy_sent": easy_sent, "errors": errs}
    kept = [q for q in KNOWLEDGE if route(clf, q, known)[1] == "SMALL"]
    sent = [q for q in IDENTITY if route(clf, q, known)[1] == "BIG"]
    out["ball 35"] = {"knowledge_kept_of_20": len(kept), "kept": kept, "identity_sent_of_15": len(sent), "sent": sent}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--target", type=float, default=0.95, help="precision of SMALL decisions on VQA val")
    ap.add_argument("--seed-weight", type=int, default=20)
    ap.add_argument("--balance", action="store_true", help="class-balanced weights (default: natural frequencies, so the "
                    "probability estimates P(the Pi's tables hold the answer | question))")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)

    tr, va = load("train"), load("val")
    seeds = seed_examples()
    qs = [r["q"] for r in tr] + [q for q, _ in seeds] * a.seed_weight
    ys = [r["type"] for r in tr] + [t for _, t in seeds] * a.seed_weight
    cnt = Counter(f for q in qs for f in set(features(q)))
    vocab = sorted(f for f, c in cnt.items() if c >= a.min_count)
    index = {f: i for i, f in enumerate(vocab)}
    X, y = matrix(qs, index), np.array([TYPES.index(t) for t in ys])
    Xv, yv = matrix([r["q"] for r in va], index), np.array([TYPES.index(r["type"]) for r in va])
    freq = np.bincount(y, minlength=len(TYPES))
    sw = (len(y) / (len(TYPES) * freq))[y] if a.balance else np.ones(len(y))
    print(f"{len(qs)} train questions, {len(vocab)} features, class counts {dict(zip(TYPES, freq.tolist()))}", flush=True)

    if a.model == "linear":
        m = LogisticRegression(C=a.C, max_iter=2000)
        m.fit(X, y, sample_weight=sw)
        layers = [(m.coef_, m.intercept_)]
    else:  # sklearn's MLP has no sample weights: balance by resampling
        idx = np.concatenate([rng.choice(np.where(y == c)[0], 20000, replace=True) for c in range(len(TYPES))])
        m = MLPClassifier((a.hidden,), activation="relu", alpha=1e-4, max_iter=30, early_stopping=True, random_state=0)
        m.fit(X[idx], y[idx])
        layers = [(w.T, b) for w, b in zip(m.coefs_, m.intercepts_)]

    z = {"vocab": np.array(vocab), "types": np.array(TYPES), "threshold": np.float32(0.0)}
    n_params = 0
    for i, (w, b) in enumerate(layers):
        q8, s = quantise(np.asarray(w, np.float32))
        z[f"w{i}"], z[f"s{i}"], z[f"b{i}"] = q8, s, np.asarray(b, np.float32)
        n_params += w.size + b.size
    out = ROOT / "pi/qclf.npz"
    np.savez_compressed(out, **z)

    # int8 model on VQA val: accuracy, and the threshold for the target precision of SMALL decisions
    clf = QuestionClassifier(out)
    P = np.stack([clf.probs(r["q"]) for r in va])
    pred = P.argmax(1)
    acc8 = float((pred == yv).mean())
    accf = float((m.predict(Xv) == yv).mean())
    small_idx = [TYPES.index(t) for t in SMALL]
    is_small = np.isin(yv, small_idx)
    pmax = P.max(1)
    pick = np.isin(pred, small_idx)
    best = None
    for th in np.round(np.arange(0.30, 0.995, 0.01), 2):
        keep = pick & (pmax >= th)
        prec = is_small[keep].mean() if keep.any() else 1
        if prec >= a.target:
            best = (float(th), float(prec), float(keep[is_small].mean()))
            break
    th, prec, recall = best if best else (0.99, float("nan"), float("nan"))
    z["threshold"] = np.float32(th)
    np.savez_compressed(out, **z)
    clf = QuestionClassifier(out)

    per = {t: float((pred[yv == i] == i).mean()) for i, t in enumerate(TYPES)}
    _, _, _, known = load_pi_vocab()
    hand = hand_tests(clf, known)
    t1 = time.perf_counter()
    for q in ["what is in front of me"] * 1000:
        clf.classify(q)
    ms = (time.perf_counter() - t1)
    curve = {}
    for t_ in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        k_ = pick & (pmax >= t_)
        curve[str(t_)] = {"precision": float(is_small[k_].mean()) if k_.any() else None, "recall": float(k_[is_small].mean())}
    meta = {"model": a.model, "balance": a.balance, "val_curve": curve, "hidden": a.hidden if a.model == "mlp" else 0, "features": len(vocab), "params": int(n_params),
            "npz_kb": round(out.stat().st_size / 1024, 1), "C": a.C, "min_count": a.min_count, "seed_weight": a.seed_weight,
            "train_questions": len(tr), "val_questions": len(va), "val_acc_float": accf, "val_acc_int8": acc8,
            "val_per_type_recall": per, "threshold": th, "target_precision": a.target, "val_small_precision": prec,
            "val_small_recall": recall, "mac_ms_per_question": ms, "hand_tests": hand, "minutes": round((time.time() - t0) / 60, 1)}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / f"models/qclf_meta_{a.model}{'_bal' if a.balance else ''}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "hand_tests"}, indent=1))
    for k, v in hand.items():
        print(k, json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
