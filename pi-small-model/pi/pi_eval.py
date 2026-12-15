"""Accuracy + speed of the MobileCLIP2-S0 small branch, run ON THE PI, on held-out COCO photos (eval_set.npz).

    python3 pi_eval.py            # all photos in eval_set.npz
    python3 pi_eval.py --n 100    # quicker

Reports:
  * true accuracy on the 5 labelled COCO categories that are in ask.py's table (chair, couch, tv, remote, book):
      - main object: which of the 5 covers most of the photo (5-way)
      - yes/no: "is there a chair?" etc. for all 5, balanced accuracy (yes-photos and no-photos count equally)
    next to EmbeddingGemma 2 (ask.py) on exactly the same photos (computed on the Mac)
  * agreement with ask.py's answers on the full tables (159 objects, 19 colours, 30 scenes)
  * question typing on 42 new questions (not ask.py's examples), and per-stage latency on the Pi
  * cos to the Mac's fp32 output (checks that the Pi computes the same thing)
"""
import argparse
import statistics
import time

import numpy as np

from pi_common import COCO6, TEMPLATES, YESNO_Q, PiAsker, yesno_answer

# New phrasings, NOT ask.py's TYPE_EXAMPLES (labels written by hand for this test).
HELDOUT = {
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


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    d = np.load("eval_set.npz")
    n = a.n or len(d["frames"])
    frames, present, main_obj = d["frames"][:n], d["present"][:n], d["main"][:n]
    asker = PiAsker(threads=a.threads)
    print(f"loaded in {asker.load_s:.1f}s; {n} photos; YESNO delta clip {asker.delta} / eg {asker.eg_delta}", flush=True)

    # image vectors (timed)
    vs, times = [], []
    for i, f in enumerate(frames):
        t = time.perf_counter()
        vs.append(asker.image(f))
        times.append((time.perf_counter() - t) * 1000)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n} images, median {statistics.median(times):.0f} ms", flush=True)
    v = np.stack(vs)
    cos_mac = float((v * d["mac_image_vecs"][:n]).sum(1).mean())

    # same photos, two ways of answering: MobileCLIP's own space (before) and the KD head into ask.py's space (after)
    t = time.perf_counter()
    ve = np.stack([asker.to_eg(x) for x in v])
    head_ms = (time.perf_counter() - t) * 1000 / n
    m = main_obj >= 0
    res = {}
    t = time.perf_counter()
    clip_ask = np.stack([asker.text(TEMPLATES["objects"].format(YESNO_Q[c])) for c in COCO6])
    text_ms = (time.perf_counter() - t) * 1000 / len(COCO6)
    for mode in ["clip", "eg"]:
        tabs = asker.tables if mode == "clip" else asker.eg_tables
        vv = v if mode == "clip" else ve
        E, names = tabs["objects"]
        rows = [names.index(YESNO_Q[c]) for c in COCO6]
        r = {"main": float(((vv @ E[rows].T).argmax(1)[m] == main_obj[m]).mean())}
        askv = clip_ask if mode == "clip" else np.stack([asker.eg_vocab[YESNO_Q[c]] for c in COCO6])
        say = yesno_answer(vv, E, askv, asker.delta if mode == "clip" else asker.eg_delta)
        r["yes"], r["no"] = float(say[present].mean()), float((~say[~present]).mean())
        r["bal"] = 0.5 * (r["yes"] + r["no"])
        for k in TEMPLATES:
            sc = vv @ tabs[k][0].T
            ok = sc.argmax(1) == d[f"eg_{k}"][:n]
            r[k] = float(ok.mean())
            if mode == "eg":
                srt = -np.sort(-sc, 1)
                sure = (srt[:, 0] - srt[:, 1]) >= asker.tau[k]
                r[k + "_sure_share"], r[k + "_sure_agree"] = float(sure.mean()), float(ok[sure].mean()) if sure.any() else 0.0
        res[mode] = r

    # question typing: text-model prototypes only (before) vs keyword rules first (after), on two question sets
    from question_test import FRESH, score
    qres = {}
    for name, qs in [("old 42", HELDOUT), ("fresh 42", FRESH)]:
        for rules in [False, True]:
            qres[(name, rules)] = score(asker, qs, rules)[:2]
    asker.use_rules = False
    t = time.perf_counter()
    asker.classify_question("what is in front of me")
    proto_ms = (time.perf_counter() - t) * 1000
    asker.use_rules = True

    times.sort()
    med = statistics.median(times)
    c, e = res["clip"], res["eg"]
    print("\n=== Small branch on this device: BEFORE (MobileCLIP alone) vs AFTER (MobileCLIP + KD head) ===")
    print(f"photos {n} | image cos to Mac fp32 {cos_mac:.4f}")
    print("\n                                      before    after    EmbeddingGemma 2 (ask.py, Mac)")
    print(f"Same answer as ask.py: objects        {pct(c['objects'])}   {pct(e['objects'])}")
    print(f"                       colours        {pct(c['colors'])}   {pct(e['colors'])}")
    print(f"                       scenes         {pct(c['scenes'])}   {pct(e['scenes'])}")
    print(f"True labels: main object, 5-way       {pct(c['main'])}   {pct(e['main'])}   {pct(float(d['eg_main_acc']))}")
    print(f"             yes/no balanced          {pct(c['bal'])}   {pct(e['bal'])}   {pct(float(d['eg_yesno_bal']))}")
    print(f"               (yes when present)     {pct(c['yes'])}   {pct(e['yes'])}")
    print(f"               (no when absent)       {pct(c['no'])}   {pct(e['no'])}")
    print("\nAfter, confident answers only (gap >= tau; the rest are spoken as 'not sure, maybe A or B'):")
    for k in TEMPLATES:
        print(f"  {k:8s} confident on {pct(e[k + '_sure_share'])} of photos, of those {pct(e[k + '_sure_agree'])} same as ask.py")
    print("\nQuestion type                         before (model)   after (rules first)")
    for name in ["old 42", "fresh 42"]:
        b, a2 = qres[(name, False)], qres[(name, True)]
        print(f"  {name:9s} exact / route         {pct(b[0])} / {pct(b[1])}   {pct(a2[0])} / {pct(a2[1])}")
    print("\nLatency on this device (ms)")
    print(f"  image model median {med:.0f} (p90 {times[int(0.9 * (len(times) - 1))]:.0f}), KD head {head_ms:.1f}, "
          f"question typing: rules ~0 / text model {proto_ms:.0f}, yes/no word via text model {text_ms:.0f}")
    print(f"  => OBJECT/COLOR/SCENE question: before ~{med + proto_ms:.0f}, after ~{med + head_ms:.0f}")

if __name__ == "__main__":
    main()
