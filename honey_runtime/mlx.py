"""Load the packed Honey release into MLX-LM without an intermediate checkpoint."""

import argparse
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.muse_glimmer import Model, ModelArgs
from transformers import AutoTokenizer

from .packed import CENTROIDS, MODEL_ID, PackedWeights, signs


class _Embedding(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self._reader = weights

    def __call__(self, ids):
        rows = np.asarray(ids)
        return mx.array(self._reader.bf16("model.language_model.embed_tokens.weight", rows))


class PackedLinear(nn.Module):
    """Evaluate in the rotated basis. Release each decoded tile before proceeding."""

    def __init__(self, reader, key):
        super().__init__()
        self._reader = reader
        self._key = key
        spec = reader.specs[key]
        self._rows, self._cols = spec["shape"]
        self._signs = mx.array(signs(key + ".weight", self._cols))
        self._gains = mx.array(CENTROIDS[spec["k_g"]], dtype=mx.float32) * 4

    def __call__(self, x):
        x = x.astype(mx.float32)
        rotated = mx.hadamard_transform((x * self._signs).reshape(-1, 512)).reshape(x.shape)
        mx.eval(rotated)
        parts = []
        stride = (16 * 1024**2) // self._cols
        for start in range(0, self._rows, stride):
            end = min(start + stride, self._rows)
            q, g, scale = self._reader.decode(self._key, start, end)
            # The factor of two in the stored coordinates cancels in normalization.
            p = mx.array(q).reshape(-1, 16).astype(mx.float32)
            gain = self._gains[mx.array(g).reshape(-1).astype(mx.int32)]
            factor = gain * mx.rsqrt(mx.sum(p * p, axis=-1))
            w = (p * factor[:, None]).reshape(end - start, self._cols)
            out = rotated @ (w * mx.array(scale)[:, None]).T
            mx.eval(out)
            parts.append(out)
        return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]


def load(source=MODEL_ID, *, workers=None, local_files_only=False):
    """Return an MLX-LM model and tokenizer. Keep the checkpoint available for mmap."""
    weights = PackedWeights(source, workers=workers, local_files_only=local_files_only)
    try:
        tok = AutoTokenizer.from_pretrained(weights.root, local_files_only=True)
        args = ModelArgs.from_dict(weights.config)
        model = Model(args)
        tower = model.model
        tower.embed_tokens = _Embedding(weights)
        tower.norm.weight = mx.array(weights.bf16("model.language_model.norm.weight"))
        seen = set()
        for i, layer in enumerate(model.layers):
            prefix = f"model.language_model.layers.{i}."
            for name in ("input_layernorm", "pre_feedforward_layernorm",
                         "post_attention_layernorm", "post_feedforward_layernorm"):
                getattr(layer, name).weight = mx.array(weights.bf16(prefix + name + ".weight"))
            for group, names in (("mlp", ("gate_proj", "up_proj", "down_proj")),
                                  ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"))):
                block = getattr(layer, group)
                for name in names:
                    key = prefix + group + "." + name
                    if list(getattr(block, name).weight.shape) != weights.specs[key]["shape"]:
                        raise ValueError(f"Unexpected projection dimensions for {key}")
                    setattr(block, name, PackedLinear(weights, key))
                    seen.add(key)
        model.lm_head = PackedLinear(weights, "lm_head")
        if seen | {"lm_head"} != set(weights.specs) or len(model.layers) != 52:
            raise ValueError("Incomplete Honey model")
        model.eval()
        return model, tok
    except BaseException:
        weights.close()
        raise


def greedy(model, ids, count):
    """Yield one token per batch row per step, using MLX-LM's per-layer KV caches."""
    if count < 1 or ids.ndim != 2 or not ids.shape[1]:
        raise ValueError("Provide nonempty [batch, length] IDs and a positive token count")
    cache = model.make_cache()
    for _ in range(count):
        logits = model(ids, cache=cache)[:, -1, :]
        if not mx.all(mx.isfinite(logits)).item():
            raise FloatingPointError("Nonfinite model output")
        ids = mx.argmax(logits, axis=-1)[:, None]
        mx.eval(ids)
        yield ids[:, 0], logits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?", default=MODEL_ID, help="Local checkpoint or the pinned Hub ID")
    ap.add_argument("--prompt", required=True, help="Raw text prefix")
    ap.add_argument("--max-new-tokens", type=int, default=2)
    ap.add_argument("--workers", type=int, help="CPU threads for E8 decoding")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 1 or (args.workers is not None and args.workers < 1):
        ap.error("Provide a prompt and positive counts")
    print(f"Loading Honey on {mx.default_device()}", file=sys.stderr)
    model, tok = load(args.source, workers=args.workers, local_files_only=args.offline)
    ids = mx.array([tok.encode(args.prompt)])
    generated = []
    for token, _ in greedy(model, ids, args.max_new_tokens):
        generated.append(token.item())
        if generated[-1] == tok.eos_token_id:
            break
    print(tok.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
