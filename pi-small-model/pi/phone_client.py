"""Stand-in for the phone: send questions to the Pi's /small_model and show what comes back.

    python3 phone_client.py --pi http://10.0.0.95:8000 -q "what is in front of me"
    python3 phone_client.py --pi http://10.0.0.95:8000 --image sample/p1.jpg -q "is this a bench"   # send a photo
    python3 phone_client.py --pi http://10.0.0.95:8000                 # type questions (blank line quits)
On "reroute", the returned frame is saved as reroute_<n>.jpg (what the phone would give Gemma).
"""
import argparse
import base64
import json
import time
import urllib.request


def ask(pi, text, image=None, token=None):
    body = {"text": text}
    if image:
        body["image_b64"] = base64.b64encode(open(image, "rb").read()).decode()
    req = urllib.request.Request(pi.rstrip("/") + "/small_model", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **({"X-Token": token} if token else {})})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    out["round_trip_ms"] = round((time.perf_counter() - t) * 1000)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", default="http://10.0.0.95:8000")
    ap.add_argument("-q", "--question")
    ap.add_argument("--image")
    ap.add_argument("--token")
    a = ap.parse_args()
    n = 0
    while True:
        q = a.question or input("question> ").strip()
        if not q:
            break
        r = ask(a.pi, q, a.image, a.token)
        img = r.pop("image_b64", None)
        if r["status"] == "answered":
            print(f"  ANSWERED: {r['answer']}")
        else:
            n += 1
            print(f"  REROUTE to big model: {r['reason']}  hint={r['hint']}")
            if img:
                open(f"reroute_{n}.jpg", "wb").write(base64.b64decode(img))
                print(f"  frame saved: reroute_{n}.jpg")
        print(f"  type={r['type']} branch={r['branch']} top3={r['top3']}")
        print(f"  Pi ms: {r['timings_ms']}  round trip {r['round_trip_ms']} ms")
        if a.question:
            break
