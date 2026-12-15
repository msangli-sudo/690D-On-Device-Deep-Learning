"""EmbeddingGemma 2 wrapper: text and images land in one shared 768-d space.

Model card facts used here (google/embeddinggemma-2):
  * images are passed with NO prefix; text uses task prefixes
  * never float16 (bfloat16 or float32 only); we use float32 on MPS/CPU
  * Matryoshka dims 768/512/256/128, re-normalise after truncating
  * the audio encoder can be left out with config_kwargs={"audio_config": None}
"""
import time

import numpy as np
import torch
from PIL import Image

MODEL_ID = "google/embeddinggemma-2"
QUESTION_PREFIX = "task: question answering | query: {}"
CLASSIFY_PREFIX = "task: classification | query: {}"


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _norm(x, dim=None):
    x = np.asarray(x, dtype=np.float32)
    if dim:
        x = x[..., :dim]
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class EmbeddingGemma2:
    def __init__(self, device=None, dim=768):
        from sentence_transformers import SentenceTransformer

        self.device = device or pick_device()
        self.dim = dim
        t = time.time()
        self.model = SentenceTransformer(
            MODEL_ID,
            device=self.device,
            model_kwargs={"torch_dtype": torch.float32},
            config_kwargs={"audio_config": None},  # text + vision only (~440M)
        )
        self.load_s = time.time() - t

    def text(self, texts, prefix=CLASSIFY_PREFIX):
        if isinstance(texts, str):
            texts = [texts]
        out = self.model.encode([prefix.format(t) if prefix else t for t in texts],
                                convert_to_numpy=True, normalize_embeddings=False)
        return _norm(out, self.dim)

    def question(self, q):
        return self.text(q, QUESTION_PREFIX)[0]

    def images(self, imgs):
        """imgs: list of PIL images. Tries the styles sentence-transformers might accept; remembers the winner."""
        if isinstance(imgs, Image.Image):
            imgs = [imgs]
        imgs = [i.convert("RGB") for i in imgs]
        styles = [self._image_style] if getattr(self, "_image_style", None) else ["pil", "dict"]
        errors = []
        for style in styles:
            try:
                inp = imgs if style == "pil" else [{"image": i} for i in imgs]
                out = self.model.encode(inp, convert_to_numpy=True, normalize_embeddings=False)
                self._image_style = style
                return _norm(out, self.dim)
            except Exception as e:  # keep every style's error for the message
                errors.append(f"{style}: {type(e).__name__}: {e}")
        raise RuntimeError("no image input style worked:\n  " + "\n  ".join(errors))
