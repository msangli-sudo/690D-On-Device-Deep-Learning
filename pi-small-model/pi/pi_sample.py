"""Ask a fixed set of questions about a few photos, on the Pi, loading the models once. Prints JSON lines.

    python3 pi_sample.py
"""
import json
import time

from PIL import Image

from pi_common import PiAsker, frame_256

COMMON = ["what is in front of me", "what colour is it", "where am I"]
PER_PHOTO = {  # (yes/no about something there, yes/no about something not there, one big-model question)
    "p1.jpg": ["is this a sandwich", "is this a laptop", "how many chairs are there"],
    "p2.jpg": ["is there a couch", "is this a car", "what does the date say"],
    "p3.jpg": ["is there a dog", "is this a bicycle", "why is the dog on the tv"],
    "p4.jpg": ["is this a remote control", "is this a pizza", "how many children are there"],
    "p5.jpg": ["is this a bench", "is this a bed", "why are the bags on the bench"],
    "p6.jpg": ["is this a vase", "is this a dog", "what is he holding it for"],
    "p7.jpg": ["is there a bed", "is this a toilet", "how many pillows are there"],
}
if __name__ == "__main__":
  asker = PiAsker()
  for name, extra in PER_PHOTO.items():
      img = Image.open(f"sample/{name}")
      t = time.perf_counter()
      v = asker.image(frame_256(img))
      image_ms = (time.perf_counter() - t) * 1000
      for q in COMMON + extra:
          r = asker.answer(None, q, v=v)
          print(json.dumps({"photo": name, "q": q, "type": r["type"], "type_conf": round(r["type_conf"], 2),
                            "branch": r["branch"], "answer": r["speech"] or r["text"],
                            "top3": [(n, round(s, 3)) for n, s in r.get("top3", [])],
                            "ms": round(sum(r["lat"].values()) + image_ms)}), flush=True)
