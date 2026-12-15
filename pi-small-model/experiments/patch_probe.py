"""Do EmbeddingGemma 2's per-patch image tokens live in the text space? (needed for spatial awareness)"""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np, torch
from PIL import Image
from glance.encoders import EmbeddingGemma2

e = EmbeddingGemma2()
m = e.model
img = Image.open(sys.argv[1]).convert("RGB")

feats = m.preprocess([img]) if hasattr(m, "preprocess") else m.tokenize([img])
print("feature keys:", {k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in feats.items()})
feats = {k: (v.to(e.device) if hasattr(v, "to") else v) for k, v in feats.items()}
with torch.no_grad():
    out = m[0](dict(feats))
print("module-0 output keys:", {k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in out.items()})
tok = out["token_embeddings"][0].float().cpu().numpy()          # [T, 768]
mask = out["attention_mask"][0].cpu().numpy().astype(bool)
tok = tok[mask]
print("tokens:", tok.shape)

# 1) does mean(tokens) equal the normal image embedding?
pooled = tok.mean(0); pooled /= np.linalg.norm(pooled)
ref = e.images([img])[0]
print("cos(mean of tokens, normal image embedding) =", round(float(pooled @ ref), 4))
