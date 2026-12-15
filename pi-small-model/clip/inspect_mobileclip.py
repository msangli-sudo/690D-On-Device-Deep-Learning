"""Download MobileCLIP2-S0, print real sizes, re-parameterise, check zero-shot sanity on the sample photos."""
import time, sys
from pathlib import Path
import torch, open_clip
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
t = time.time()
model, _, preprocess = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
tok = open_clip.get_tokenizer("MobileCLIP2-S0")
model.eval()
print(f"loaded in {time.time()-t:.0f}s")
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"image params {count(model.visual)/1e6:.2f}M  text params {(count(model)-count(model.visual))/1e6:.2f}M  total {count(model)/1e6:.2f}M")
print("preprocess:", preprocess)
try:
    from timm.utils.model import reparameterize_model
    model = reparameterize_model(model)
    print(f"after reparameterise: image params {count(model.visual)/1e6:.2f}M")
except Exception as e:
    print("reparameterise failed:", e)
objs = [l.strip() for l in (ROOT / "tables/objects.txt").read_text().splitlines() if l.strip()]
with torch.no_grad():
    tv = model.encode_text(tok([f"a photo of a {o}" for o in objs]))
    tv = tv / tv.norm(dim=-1, keepdim=True)
    for p in sorted((ROOT / "data/samples").glob("*.jpg")):
        iv = model.encode_image(preprocess(Image.open(p).convert("RGB"))[None])
        iv = iv / iv.norm(dim=-1, keepdim=True)
        s = (iv @ tv.T)[0]
        top = s.topk(3)
        print(p.name, [(objs[i], round(float(v), 3)) for v, i in zip(top.values, top.indices)])
    print("embedding dim", tv.shape[1])
