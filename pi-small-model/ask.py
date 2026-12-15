"""webcam frame + typed question -> EmbeddingGemma 2 -> spoken answer (zero-shot, no training yet).

    python ask.py                      # webcam preview; type a question + Enter in the terminal
    python ask.py --image photo.jpg    # one photo, no webcam
    python ask.py --image photo.jpg -q "what is this"

How it answers (all with the one shared embedding space):
  1. question -> vector q.  Its TYPE is the nearest of a few example questions per type (cosine on q).
  2. frame    -> vector v.
  3. OBJECT/COLOR/SCENE: answer = the table entry whose text vector is closest to v.
     YESNO: "is this a mug?" -> compare v with "a photo of a mug" against the best object.
  4. COUNT/READ/REASON: needs the big model (Gemma E2B), which is not wired up yet.
"""
import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from glance.encoders import EmbeddingGemma2

HERE = Path(__file__).parent
ANSWER_TEMPLATE = "a photo of a {}"  # step 0 (check_encoder.py) picks the best one
YESNO_DELTA = 0.02  # "yes" if the asked thing scores within this of the best object

TYPE_EXAMPLES = {
    "OBJECT": ["what is this", "what am I looking at", "what's that object", "identify this",
               "what do you see", "what is in front of me", "tell me what this is"],
    "YESNO": ["is this a mug", "is that a dog", "are these apples", "is it a laptop",
              "is this my phone", "is there a cat", "does this look like a book"],
    "COLOR": ["what colour is this", "what color is it", "what is the colour of the object",
              "which color is that", "what shade is this"],
    "SCENE": ["where am I", "what kind of room is this", "what place is this",
              "what's the setting", "am I indoors or outside", "what room am I in"],
    "COUNT": ["how many are there", "how many people are in the picture", "count the objects",
              "how many cups are on the table", "what number of items"],
    "READ": ["what does the sign say", "read this for me", "what is written here",
             "what's the text on this page", "what does the label say"],
    "REASON": ["why is this here", "what is it used for", "is it safe to eat this",
               "what should I do with this", "how do I use this", "explain what is happening"],
}
SMALL = {"OBJECT", "YESNO", "COLOR", "SCENE"}


def read_table(name):
    return [l.strip() for l in (HERE / "tables" / f"{name}.txt").read_text().splitlines() if l.strip()]


class Asker:
    def __init__(self, dim=768):
        print("loading EmbeddingGemma 2 ...", flush=True)
        self.enc = EmbeddingGemma2(dim=dim)
        print(f"  loaded on {self.enc.device} in {self.enc.load_s:.1f}s", flush=True)
        t = time.time()
        # type prototypes: one mean question vector per type
        self.types = list(TYPE_EXAMPLES)
        self.type_vecs = np.stack([self._unit(np.mean(
            [self.enc.question(q) for q in TYPE_EXAMPLES[t_]], axis=0)) for t_ in self.types])
        # answer tables, embedded once
        self.objects = read_table("objects")
        self.colors = read_table("colors")
        self.scenes = read_table("scenes")
        self.obj_vecs = self.enc.text([ANSWER_TEMPLATE.format(o) for o in self.objects], None)
        self.col_vecs = self.enc.text([f"a photo of a {c} object" for c in self.colors], None)
        self.scn_vecs = self.enc.text([f"a photo of {s}" for s in self.scenes], None)
        print(f"  tables embedded in {time.time() - t:.1f}s", flush=True)

    @staticmethod
    def _unit(x):
        return x / max(np.linalg.norm(x), 1e-8)

    def classify_question(self, q):
        qv = self.enc.question(q)
        sims = self.type_vecs @ qv
        p = np.exp(sims * 30)
        p /= p.sum()  # sharpened softmax, only so we can show a confidence-ish number
        i = int(sims.argmax())
        return self.types[i], float(p[i]), qv

    def answer(self, frame, question):
        lat = {}
        t = time.time()
        qtype, tconf, _ = self.classify_question(question)
        lat["question_ms"] = (time.time() - t) * 1000
        t = time.time()
        v = self.enc.images(frame)[0]
        lat["image_ms"] = (time.time() - t) * 1000

        if qtype not in SMALL:
            return dict(type=qtype, type_conf=tconf, branch="BIG", speech=None,
                        text=f"[{qtype}] needs the big model (Gemma E2B), not wired up yet", lat=lat)

        obj_sims = self.obj_vecs @ v
        top = np.argsort(-obj_sims)[:3]
        if qtype == "OBJECT":
            speech = f"That looks like a {self.objects[top[0]]}."
            top3 = [(self.objects[i], float(obj_sims[i])) for i in top]
        elif qtype == "COLOR":
            s = self.col_vecs @ v
            j = np.argsort(-s)[:3]
            speech = f"It looks {self.colors[j[0]]}."
            top3 = [(self.colors[i], float(s[i])) for i in j]
        elif qtype == "SCENE":
            s = self.scn_vecs @ v
            j = np.argsort(-s)[:3]
            speech = f"Looks like {self.scenes[j[0]]}."
            top3 = [(self.scenes[i], float(s[i])) for i in j]
        else:  # YESNO
            thing = self._asked_thing(question)
            tv = self.enc.text(ANSWER_TEMPLATE.format(thing), None)[0]
            asked = float(tv @ v)
            best = float(obj_sims[top[0]])
            yes = asked >= best - YESNO_DELTA
            speech = "Yes." if yes else f"No, it looks like a {self.objects[top[0]]}."
            top3 = [(f"asked: {thing}", asked)] + [(self.objects[i], float(obj_sims[i])) for i in top[:2]]
        return dict(type=qtype, type_conf=tconf, branch="SMALL", speech=speech, top3=top3, lat=lat)

    @staticmethod
    def _asked_thing(q):
        words = q.lower().strip(" ?!.").split()
        drop = {"is", "are", "does", "do", "this", "that", "these", "those", "there", "it", "a", "an",
                "the", "my", "any", "look", "like", "looks", "a", "some"}
        kept = [w for w in words if w not in drop]
        return " ".join(kept) or "object"


MUTE = False


def say(text):
    if not MUTE:
        subprocess.Popen(["say", text])


def show(res):
    print(f"  type={res['type']} ({res['type_conf']:.2f})  branch={res['branch']}")
    for name, s in res.get("top3", []):
        print(f"    {s:.3f}  {name}")
    print(f"  -> {res['speech'] or res['text']}")
    print("  latency: " + "  ".join(f"{k}={v:.0f}" for k, v in res["lat"].items()), flush=True)


def run_image(asker, path, question):
    frame = Image.open(path)
    questions = [question] if question else None
    if questions:
        for q in questions:
            res = asker.answer(frame, q)
            show(res)
            if res["speech"]:
                say(res["speech"])
        return
    print("type a question (blank line to quit)")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            break
        res = asker.answer(frame, line)
        show(res)
        if res["speech"]:
            say(res["speech"])


def open_camera(cam=None, quiet=False):
    """Open camera index `cam`. With cam=None pick the built-in one: macOS lists an iPhone (Continuity
    Camera, 1080p) as a webcam too, and it disconnects whenever the phone locks or moves away, so prefer
    the lowest-resolution camera that works (the FaceTime camera is 720p)."""
    import cv2

    if cam is not None:
        cap = cv2.VideoCapture(cam)
        if not cap.isOpened():
            sys.exit(f"could not open camera {cam} (macOS: allow Camera for this app in Privacy & Security)")
        return cap, cam
    found = []
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            cap.release()
            continue
        ok, f = cap.read()
        if ok:
            found.append((f.shape[0] * f.shape[1], i, f.shape[1], f.shape[0]))
        cap.release()
    if not found:
        sys.exit("no working camera (macOS: allow Camera for this app in Privacy & Security)")
    _, i, w, h = min(found)
    if not quiet:
        print(f"using camera {i} ({w}x{h}); all: {[(c[1], f'{c[2]}x{c[3]}') for c in found]}  (override with --cam N)")
    return cv2.VideoCapture(i), i


def run_webcam(asker, cam):
    import cv2

    cap, cam = open_camera(cam)
    qs = queue.Queue()

    def reader():
        for line in sys.stdin:
            qs.put(line.strip())
        qs.put(None)

    threading.Thread(target=reader, daemon=True).start()
    print("webcam on. type a question + Enter (e.g. 'what is this', 'what colour is it', 'is this a mug'); Ctrl-C quits")
    overlay = ""
    fails = 0
    while True:
        ok, bgr = cap.read()
        if not ok:  # camera dropped (phone locked, cable, sleep): reopen instead of quitting
            fails += 1
            if fails == 1:
                print("camera stopped sending frames, reconnecting ...", flush=True)
            cap.release()
            time.sleep(1)
            cap, cam = open_camera(cam, quiet=True)
            if fails > 30:
                sys.exit("camera did not come back; check that it is free and permitted")
            continue
        fails = 0
        view = bgr.copy()
        if overlay:
            cv2.putText(view, overlay, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Specsy (type questions in the terminal)", view)
        cv2.waitKey(1)
        try:
            q = qs.get_nowait()
        except queue.Empty:
            continue
        if q is None:
            break
        if not q:
            continue
        frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = asker.answer(frame, q)
        show(res)
        overlay = res["speech"] or res["type"]
        if res["speech"]:
            say(res["speech"])
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="use this photo instead of the webcam")
    ap.add_argument("-q", "--question", help="with --image: ask this once and exit")
    ap.add_argument("--cam", type=int, default=None, help="camera index; default picks the built-in one")
    ap.add_argument("--mute", action="store_true", help="print only, do not speak")
    ap.add_argument("--dim", type=int, default=768, choices=[768, 512, 256, 128])
    a = ap.parse_args()
    MUTE = a.mute
    asker = Asker(a.dim)
    run_image(asker, a.image, a.question) if a.image else run_webcam(asker, a.cam)
