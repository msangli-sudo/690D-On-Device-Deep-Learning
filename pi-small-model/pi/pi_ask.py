"""ask.py on the Raspberry Pi, with MobileCLIP2-S0 (everything runs on the Pi).

    python3 pi_ask.py --image photo.jpg -q "what is this"   # one question, one photo
    python3 pi_ask.py --image photo.jpg                     # then type questions (blank line quits)
    python3 pi_ask.py --cam 0                               # USB webcam (needs: pip install opencv-python-headless)
    add --speak to say answers aloud (needs: sudo apt install espeak-ng)
    add --plain to always state the top answer; --mode clip for the old MobileCLIP-only answers
"""
import argparse
import shutil
import subprocess
import sys

from PIL import Image

from pi_common import PiAsker


def say(text, on):
    if on and text and shutil.which("espeak-ng"):
        subprocess.Popen(["espeak-ng", text], stderr=subprocess.DEVNULL)


def show(res):
    print(f"  type={res['type']} ({res['type_conf']:.2f})  branch={res['branch']}")
    for name, s in res.get("top3", []):
        print(f"    {s:.3f}  {name}")
    print(f"  -> {res['speech'] or res['text']}")
    print("  latency ms: " + "  ".join(f"{k[:-3]}={v:.0f}" for k, v in res["lat"].items()), flush=True)


def grab(cam):
    import cv2
    cap = cv2.VideoCapture(cam)
    for _ in range(5):  # let exposure settle
        ok, bgr = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"could not read camera {cam}")
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("-q", "--question")
    ap.add_argument("--cam", type=int, default=None)
    ap.add_argument("--speak", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hedge", action="store_true",
                    help="unclear answers: say 'I'm not sure, maybe A or B' instead of handing them to the big model")
    ap.add_argument("--plain", action="store_true", help="always state the top answer (no 'I'm not sure, maybe A or B')")
    ap.add_argument("--mode", default="eg", choices=["eg", "clip"],
                    help="eg: answers like ask.py (MobileCLIP + distilled head, default); clip: MobileCLIP alone")
    a = ap.parse_args()
    if not a.image and a.cam is None:
        sys.exit("give --image photo.jpg or --cam 0")
    asker = PiAsker(threads=a.threads, mode=a.mode)
    asker.hedge = not a.plain
    asker.unsure = "hedge" if a.hedge else "big"
    print(f"loaded MobileCLIP2-S0 in {asker.load_s:.1f}s (YESNO delta {asker.delta})")
    questions = [a.question] if a.question else None
    if questions is None:
        print("type a question (blank line to quit)")
    while True:
        q = questions.pop() if questions else (None if a.question else sys.stdin.readline().strip())
        if not q:
            break
        img = Image.open(a.image) if a.image else grab(a.cam)
        res = asker.answer(img, q)
        show(res)
        say(res["speech"], a.speak)
