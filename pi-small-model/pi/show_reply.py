"""Print a /small_model reply (JSON on stdin) in a few readable lines. Used by ask.sh."""
import json
import sys

try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit("  no reply: is the server running?  bash ~/pi/start_server.sh")
if d.get("status") == "answered":
    print("  ANSWER:  " + d["answer"])
elif d.get("status") == "reroute":
    print("  REROUTE: " + d["reason"] + (f"  (hint: {d['hint']})" if d.get("hint") else ""))
else:
    print("  ERROR:   " + str(d.get("error")))
top = ", ".join(f"{n} {s:.3f}" for n, s in d.get("top3", []))
t = d.get("timings_ms", {})
print(f"  type={d.get('type')}  branch={d.get('branch')}  {top}")
print(f"  {t.get('total_ms', 0):.0f} ms  (camera {t.get('capture_ms', 0):.0f}, model {t.get('image_ms', 0):.0f})")
