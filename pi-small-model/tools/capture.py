"""Save about 1 webcam frame per second while you walk around (glasses-like photos for testing the student).

    .venv-teacher/bin/python tools/capture.py                 # Ctrl-C (or q in the preview) to stop
    .venv-teacher/bin/python tools/capture.py --fps 1 --cam 0

Frames go to data/glasses/frames/NNNNN.jpg. Re-running continues the numbering, so you can do several walks.
Tip: hold the laptop (or a phone used as Continuity Camera) at eye height, point it at things the way your
head would, and include rooms, objects close up, colourful things, outdoors if you can.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ask import open_camera  # same camera choice as ask.py (prefers the built-in camera)

ap = argparse.ArgumentParser()
ap.add_argument("--fps", type=float, default=1.0)
ap.add_argument("--cam", type=int, default=None)
ap.add_argument("--out", default=str(ROOT / "data/glasses/frames"))
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
n = len(list(out.glob("*.jpg")))
cap, cam = open_camera(a.cam)
print(f"saving to {out}, starting at #{n}. Ctrl-C or q to stop.")
last = 0.0
try:
    while True:
        ok, bgr = cap.read()
        if not ok:
            time.sleep(0.2)
            continue
        now = time.time()
        if now - last >= 1.0 / a.fps:
            cv2.imwrite(str(out / f"{n:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
            last = now
            if n % 10 == 0:
                print(f"  {n} frames", flush=True)
        view = bgr.copy()
        cv2.putText(view, f"{n} frames (q to stop)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("capture", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    pass
cap.release()
cv2.destroyAllWindows()
print(f"done: {n} frames in {out}")
