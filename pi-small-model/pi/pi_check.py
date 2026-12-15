"""Run on the Raspberry Pi: checks the OS, then times each MobileCLIP ONNX model in this folder and checks its
output against the Mac's (reference.npz).

    python3 pi_check.py            # all *.onnx files next to this script
    python3 pi_check.py --runs 30  # more runs for steadier numbers
"""
import argparse, os, platform, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).parent
print(f"machine {platform.machine()}  python {platform.python_version()}  64-bit {sys.maxsize > 2**32}")
try:
    print(open("/etc/os-release").read().split("PRETTY_NAME=")[1].split("\n")[0])
    print(open("/proc/device-tree/model").read().strip("\x00"))
except Exception:
    pass
if platform.machine() not in ("aarch64", "arm64"):
    sys.exit("This is a 32-bit OS (or not ARM64). onnxruntime only ships ARM64 wheels: install 64-bit Raspberry Pi "
             "OS Lite (see README.md) and run again.")
try:
    import numpy as np
    import onnxruntime as ort
except ImportError:
    sys.exit("missing packages: run  pip install onnxruntime numpy  (see README.md)")

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=15)
ap.add_argument("--threads", type=int, nargs="+", default=[4, 1])
a = ap.parse_args()
ref = np.load(HERE / "reference.npz")
print(f"onnxruntime {ort.__version__}, numpy {np.__version__}, {os.cpu_count()} cores")
try:
    print("temperature", open("/sys/class/thermal/thermal_zone0/temp").read().strip()[:-3], "C")
except Exception:
    pass

for f in sorted(HERE.glob("*.onnx")):
    kind = "image" if f.name.startswith("image") else "text"
    x = ref["frames"] if kind == "image" else ref["ids"]
    want = ref["image_vecs"] if kind == "image" else ref["text_vecs"]
    feed_name = "rgb" if kind == "image" else "ids"
    for th in a.threads:
        so = ort.SessionOptions()
        so.intra_op_num_threads = th
        t = time.time()
        s = ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])
        load_s = time.time() - t
        outs = np.concatenate([s.run(None, {feed_name: x[i:i + 1]})[0] for i in range(len(x))])
        cos = float((outs * want).sum(1).mean())
        times = []
        for i in range(a.runs):
            t = time.perf_counter()
            s.run(None, {feed_name: x[i % len(x):i % len(x) + 1]})
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        print(f"{f.name:22s} {f.stat().st_size/1e6:6.1f} MB  threads {th}: median {statistics.median(times):7.0f} ms  "
              f"p90 {times[int(0.9 * (len(times) - 1))]:7.0f} ms  load {load_s:4.1f} s  cos to Mac fp32 {cos:.4f}", flush=True)
