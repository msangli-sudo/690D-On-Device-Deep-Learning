"""Glasses server on the Raspberry Pi: the phone sends a question, the Pi grabs a webcam frame and runs the
small model (MobileCLIP2-S0 image model + our distilled head -> ask.py's EmbeddingGemma 2 answer tables).

    python3 server.py                       # http://<pi>:8000; webcam kept open with OpenCV (else fswebcam)
    python3 server.py --camera fswebcam     # the tested fswebcam command per question (slower: ~2-4 s)
    python3 server.py --camera file:sample/p1.jpg   # no webcam: always this photo (tests)

Phone -> Pi:
    POST /small_model   {"text": "what is in front of me"}          (or GET /small_model?text=...)
    optional: "image_b64": a JPEG to use instead of the webcam (tests), "return_image": true

Pi -> phone (JSON):
    status "answered": the small model is confident.  "answer" = the sentence to speak.
    status "reroute":  send it to the big model (Gemma on the phone). Includes the frame ("image_b64", JPEG)
                       so the phone can give Gemma the same picture, "reason", and "hint" (the small model's
                       best guess, if it had one; it may be wrong).
    always: type, branch, top3, timings_ms.

Per request: the webcam capture runs in parallel with question typing. If the question type already needs the
big model (COUNT / READ / REASON, or a yes/no about an unknown thing), the image model is skipped.
    GET /            test page: open http://<pi>:8000 in the phone's browser, type a question
    GET /health      model + camera status
    GET /image       a NEW webcam photo (JPEG); /image?format=json -> {"image_b64": ..., "capture_ms": ...}
    GET /frame.jpg   the frame used for the last question
"""
import argparse
import base64
import io
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from pi_common import PiAsker


class Camera:
    """kind: 'opencv' (keeps the webcam open, ~0.1-0.3 s per frame), 'fswebcam' (opens it per frame, ~2-4 s),
    'auto' (opencv if installed, else fswebcam), or 'file:<path>' (tests). Retries and re-opens if the
    webcam drops off USB (seen on the Pi 3B+ with a weak power supply)."""

    def __init__(self, kind="auto", device="/dev/video0", res="640x480", skip=5):
        if kind == "auto":
            try:
                import cv2  # noqa: F401
                kind = "opencv"
            except ImportError:
                kind = "fswebcam"
        self.kind, self.device, self.res, self.skip = kind, device, res, skip
        self.cap = None
        self.lock = threading.Lock()  # one capture at a time
        if kind == "opencv":
            import cv2
            self.cv2 = cv2
            self._open()

    def _open(self):
        cv2 = self.cv2
        if self.cap is not None:
            self.cap.release()
        dev = int(self.device[len("/dev/video"):]) if self.device.startswith("/dev/video") else self.device
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        w, h = (int(x) for x in self.res.split("x"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(self.skip):  # let exposure settle once, at start-up
            self.cap.read()

    def _grab_opencv(self):
        cv2 = self.cv2
        if self.cap is None or not self.cap.isOpened():
            self._open()
        for _ in range(2):  # drop frames that were waiting in the driver's buffer: we want "now"
            self.cap.grab()
        ok, bgr = self.cap.read()
        if not ok:
            raise RuntimeError(f"no frame from {self.device}")
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), jpg.tobytes()

    def _grab_fswebcam(self):
        # the command Ujwal tested, written to RAM (/dev/shm) instead of the SD card
        d = "/dev/shm" if os.path.isdir("/dev/shm") else None
        with tempfile.NamedTemporaryFile(suffix=".jpg", dir=d) as f:
            r = subprocess.run(["fswebcam", "-q", "-d", self.device, "-r", self.res, "--no-banner",
                                "-S", str(self.skip), "--jpeg", "90", f.name],
                               capture_output=True, text=True, timeout=15)
            data = open(f.name, "rb").read()
        if not data:
            raise RuntimeError(f"fswebcam gave no image: {r.stderr.strip()[-200:]}")
        return Image.open(io.BytesIO(data)).convert("RGB"), data

    def grab(self):
        """-> (PIL RGB image, JPEG bytes). 3 tries, re-opening the webcam in between."""
        if self.kind.startswith("file:"):
            data = open(self.kind[5:], "rb").read()
            return Image.open(io.BytesIO(data)).convert("RGB"), data
        with self.lock:
            return self._grab_retry()

    def _grab_retry(self):
        err = None
        for attempt in range(3):
            try:
                return self._grab_opencv() if self.kind == "opencv" else self._grab_fswebcam()
            except Exception as e:  # webcam busy or briefly gone from USB
                err = e
                time.sleep(1.0)
                if self.kind == "opencv":
                    try:
                        self._open()
                    except Exception:
                        pass
        raise RuntimeError(f"camera failed 3 times: {err}")


class Glance:
    def __init__(self, asker, camera, log_path=None):
        self.asker, self.camera, self.log_path = asker, camera, log_path
        self.model_lock = threading.Lock()  # one inference at a time: ONNX Runtime already uses all 4 cores
        self.pool = ThreadPoolExecutor(2)
        self.last_jpeg = None

    def small_model(self, text, image_b64=None, return_image=False):
        t0 = time.perf_counter()
        ms = lambda t: round((time.perf_counter() - t) * 1000, 1)
        lat = {}

        def capture():
            t = time.perf_counter()
            if image_b64:
                data = base64.b64decode(image_b64)
                img = Image.open(io.BytesIO(data)).convert("RGB")
            else:
                img, data = self.camera.grab()
            lat["capture_ms"] = ms(t)
            return img, data

        fut = self.pool.submit(capture)  # the camera works while we type the question
        with self.model_lock:
            t = time.perf_counter()
            qtype, tconf = self.asker.classify_question(text)
            lat["question_ms"] = ms(t)
            route = self.asker.route(text, qtype)
            img, jpeg = fut.result()
            self.last_jpeg = jpeg
            if route == "BIG":  # the type alone decides: don't spend ~0.7 s on the image model
                res = dict(type=qtype, type_conf=tconf, branch="BIG", speech=None, lat={},
                           text=f"[{qtype}] needs the big model")
            else:
                res = self.asker.answer(img, text, qtype=qtype, tconf=tconf)
        lat.update({k: round(v, 1) for k, v in res["lat"].items()})
        answered = res["branch"] in ("SMALL", "SMALL_UNSURE")
        top3 = [[n, round(s, 4)] for n, s in res.get("top3", [])]
        out = {
            "status": "answered" if answered else "reroute",
            "answer": res["speech"] if answered else None,
            "question": text,
            "type": qtype,
            "type_conf": round(tconf, 3),
            "branch": res["branch"],
            "reason": None if answered else res.get("text"),
            "hint": None if answered or not top3 or top3[0][0].startswith("asked:") else top3[0][0],
            "top3": top3,
        }
        if not answered or return_image:
            out["image_b64"] = base64.b64encode(jpeg).decode()
        lat["total_ms"] = ms(t0)
        out["timings_ms"] = lat
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    **{k: v for k, v in out.items() if k != "image_b64"}}) + "\n")
        return out


def make_handler(glance, token):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            if ctype == "application/json":
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            if token and self.headers.get("X-Token") != token:
                self._send(401, {"error": "bad or missing X-Token"})
                return False
            return True

        def _run(self, req):
            text = (req.get("text") or req.get("question") or "").strip()
            if not text:
                return self._send(400, {"error": "give 'text' (the question)"})
            try:
                self._send(200, glance.small_model(text, req.get("image_b64"), bool(req.get("return_image"))))
            except Exception as e:  # camera or model failure: the phone should use the big model with its own camera
                self._send(500, {"status": "error", "error": f"{type(e).__name__}: {e}",
                                 "advice": "reroute to the big model; no Pi frame available"})

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):  # test page: open http://<pi>:8000 on the phone
                return self._send(200, (Path(__file__).parent / "test_page.html").read_bytes(), "text/html")
            if u.path == "/health":
                return self._send(200, {"ok": True, "model": "MobileCLIP2-S0 + distilled EmbeddingGemma 2 head",
                                        "mode": glance.asker.mode, "camera": glance.camera.kind})
            if not self._authorised():
                return
            if u.path in ("/image", "/image.jpg"):  # a NEW webcam photo, no model
                try:
                    t = time.perf_counter()
                    _, jpeg = glance.camera.grab()
                    glance.last_jpeg = jpeg
                except Exception as e:
                    return self._send(500, {"status": "error", "error": f"{type(e).__name__}: {e}"})
                if parse_qs(u.query).get("format", [""])[0] == "json":
                    return self._send(200, {"status": "ok", "image_b64": base64.b64encode(jpeg).decode(),
                                            "capture_ms": round((time.perf_counter() - t) * 1000, 1)})
                return self._send(200, jpeg, "image/jpeg")
            if u.path == "/frame.jpg":
                if glance.last_jpeg is None:
                    return self._send(404, {"error": "no frame yet"})
                return self._send(200, glance.last_jpeg, "image/jpeg")
            if u.path == "/small_model":
                q = parse_qs(u.query)
                return self._run({"text": q.get("text", [""])[0], "return_image": q.get("return_image", [""])[0]})
            self._send(404, {"error": "use POST /small_model, GET /image, GET /health or GET /frame.jpg"})

        def do_POST(self):
            if not self._authorised():
                return
            if urlparse(self.path).path != "/small_model":
                return self._send(404, {"error": "use POST /small_model"})
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            try:
                req = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                req = {"text": raw.decode(errors="replace")}  # plain-text body = the question
            self._run(req)

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--camera", default="auto", help="auto | opencv | fswebcam | file:<photo.jpg>")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--skip", type=int, default=5, help="fswebcam: frames to skip so exposure settles")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hedge", action="store_true",
                    help="unclear answers: say 'I'm not sure, maybe A or B' instead of rerouting")
    ap.add_argument("--token", default=os.environ.get("GLANCE_TOKEN"),
                    help="if set, requests need header X-Token: <token>")
    ap.add_argument("--log", default="server_log.jsonl")
    a = ap.parse_args()

    asker = PiAsker(threads=a.threads, mode="eg")
    asker.unsure = "hedge" if a.hedge else "big"
    print(f"loaded MobileCLIP2-S0 + distilled head in {asker.load_s:.1f}s", flush=True)
    cam = Camera(a.camera, a.device, a.res, a.skip)
    glance = Glance(asker, cam, a.log)
    # warm-up: the first ONNX run is slow; do it now, not on the phone's first question
    import numpy as np
    t = time.time()
    asker.image(np.zeros((256, 256, 3), np.uint8))
    asker.text("what is this")
    print(f"warm-up {time.time() - t:.1f}s; camera={cam.kind}; listening on http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(glance, a.token)).serve_forever()
