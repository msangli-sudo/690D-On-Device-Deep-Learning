"""SigLIP B/16 (Google's CLIP-style image-text model) as the TEACHER. Training time only, never shipped.

The phone runs the distilled student (distill.py) and a table of text embeddings that this teacher
computes once, offline (vocab.py). The forward pass below is written from scratch in JAX against the
public big_vision checkpoint, so no third-party model code runs.

    pip install "jax[cpu]" sentencepiece pillow numpy
    curl -O https://storage.googleapis.com/big_vision/siglip/webli_en_b16_224_63724782.npz
    curl -O https://storage.googleapis.com/t5-data/vocabs/cc_en.32000/sentencepiece.model
"""
import jax
import jax.numpy as jnp
import numpy as np
import sentencepiece as spm

SEQLEN = 64
HEADS = 12


def _ln(p, x, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * p["scale"] + p["bias"]


def _mlp(p, x):
    h = jax.nn.gelu(x @ p["Dense_0"]["kernel"] + p["Dense_0"]["bias"], approximate=True)
    return h @ p["Dense_1"]["kernel"] + p["Dense_1"]["bias"]


def _mha(p, q_in, kv_in):
    q = jnp.einsum("bnd,dhk->bnhk", q_in, p["query"]["kernel"]) + p["query"]["bias"]
    k = jnp.einsum("bnd,dhk->bnhk", kv_in, p["key"]["kernel"]) + p["key"]["bias"]
    v = jnp.einsum("bnd,dhk->bnhk", kv_in, p["value"]["kernel"]) + p["value"]["bias"]
    a = jax.nn.softmax(jnp.einsum("bqhk,bshk->bhqs", q, k) / jnp.sqrt(q.shape[-1]), axis=-1)
    o = jnp.einsum("bhqs,bshk->bqhk", a, v)
    return jnp.einsum("bqhk,hkd->bqd", o, p["out"]["kernel"]) + p["out"]["bias"]


def _encoder(p, x, prefix, depth=12):
    for i in range(depth):
        b = p[f"{prefix}{i}"]
        y = _ln(b["LayerNorm_0"], x)
        x = x + _mha(b["MultiHeadDotProductAttention_0"], y, y)
        x = x + _mlp(b["MlpBlock_0"], _ln(b["LayerNorm_1"], x))
    return x


def _image(p, x):
    """x: (B, 224, 224, 3) in [-1, 1] -> (B, 768)"""
    x = jax.lax.conv_general_dilated(x, p["embedding"]["kernel"], (16, 16), "VALID",
                                     dimension_numbers=("NHWC", "HWIO", "NHWC")) + p["embedding"]["bias"]
    x = x.reshape(x.shape[0], -1, x.shape[-1]) + p["pos_embedding"]
    x = _ln(p["Transformer"]["encoder_norm"], _encoder(p["Transformer"], x, "encoderblock_"))
    h = p["MAPHead_0"]  # attention pooling: one learned probe attends over all patches
    probe = jnp.tile(h["probe"], (x.shape[0], 1, 1))
    x = _mha(h["MultiHeadDotProductAttention_0"], probe, x)
    x = x + _mlp(h["MlpBlock_0"], _ln(h["LayerNorm_0"], x))
    return x[:, 0]


def _text(p, ids):
    x = p["Embed_0"]["embedding"][ids] + p["pos_embedding"]
    x = _ln(p["Encoder_0"]["encoder_norm"], _encoder(p["Encoder_0"], x, "encoderblock_"))
    return x[:, -1] @ p["head"]["kernel"] + p["head"]["bias"]  # "last" pooling


def _nest(flat):
    tree = {}
    for k, v in flat.items():
        node = tree
        parts = k.split("/")[1:]  # drop the leading "params"
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = jnp.asarray(v)
    return tree


class SigLIP:
    def __init__(self, ckpt, spm_model):
        with np.load(ckpt, allow_pickle=False) as z:
            self.p = _nest({k: z[k] for k in z.files})
        self.sp = spm.SentencePieceProcessor(model_file=spm_model)
        self.t = float(np.exp(np.asarray(self.p["t"]).squeeze()))
        self.b = float(np.asarray(self.p["b"]).squeeze())
        self._img = jax.jit(_image)
        self._txt = jax.jit(_text)

    def embed_images(self, rgb_uint8_224):
        """(N, 224, 224, 3) uint8 -> (N, 768), L2-normalised."""
        x = jnp.asarray(rgb_uint8_224, jnp.float32) / 127.5 - 1.0
        z = np.asarray(self._img(self.p["img"], x))
        return z / np.linalg.norm(z, axis=-1, keepdims=True)

    def tokenize(self, texts):
        out = np.ones((len(texts), SEQLEN), np.int32)  # "sticky" EOS: id 1 also pads
        for i, t in enumerate(texts):
            ids = self.sp.encode(t.lower())[: SEQLEN - 1] + [1]
            out[i, : len(ids)] = ids
        return out

    def embed_texts(self, texts, batch=64):
        zs = []
        for i in range(0, len(texts), batch):
            z = np.asarray(self._txt(self.p["txt"], jnp.asarray(self.tokenize(texts[i: i + batch]))))
            zs.append(z / np.linalg.norm(z, axis=-1, keepdims=True))
        return np.concatenate(zs)

    def prob(self, img_emb, txt_emb):
        """SigLIP's own sigmoid: P(this text matches this image), independently for each text."""
        return 1 / (1 + np.exp(-(img_emb @ txt_emb.T * self.t + self.b)))
