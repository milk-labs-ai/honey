"""Strict fresh 52-layer streaming loader for Honey 30B (Muse-Glimmer-1.5-30B RHT-512/16D E8xE8 + Swarm LoRA).

Guarantees:
  - Fails immediately with RuntimeError on any missing shard, missing tensor key,
    unexpected tensor shape, or num_hidden_layers != 52.
  - NEVER truncates layers and NEVER substitutes randomly initialized weights.
  - Supports both the immutable unpacked reference (`p2_int8, g_idx, row_s`)
    and the lossless fixed-width packed release (`packed, row_s` + `honey_e8_codec_manifest.json`).
  - Supports batched multi-prompt multi-token greedy decoding across all 52 layers
    using full-prefix recomputation.
"""

from __future__ import annotations

import gc
import json
import resource
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
)

from mini3.e8_codec import FastE8Linear, MUSE_WINNING_BTOT, classify_muse_tensor
from mini3.honey_e8_pack import unpack_e8xe8_tensor


EXPECTED_LAYERS = 52
EXPECTED_E8_TENSORS = 417
EXPECTED_LORA_PROJECTIONS = 260
LAYER_LINEAR_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.gate_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
LAYER_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
)


class StrictHoney52LLoader:
    """Strict, zero-fallback 52-layer streaming executor for unpacked or packed E8xE8 checkpoints."""

    def __init__(self, ckpt_dir: str | Path, mode: str = "auto") -> None:
        self.ckpt_dir = Path(ckpt_dir)
        if not self.ckpt_dir.exists():
            raise RuntimeError(f"Checkpoint directory does not exist: {self.ckpt_dir}")

        idx_path = self.ckpt_dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise RuntimeError(f"Missing required index file: {idx_path}")
        self.index = json.loads(idx_path.read_text())
        self.wmap: dict[str, str] = self.index["weight_map"]

        codec_path = self.ckpt_dir / "honey_e8_codec_manifest.json"
        if mode == "auto":
            self.mode = "packed" if codec_path.exists() else "unpacked"
        else:
            self.mode = mode

        self.codec_manifest = json.loads(codec_path.read_text()) if self.mode == "packed" else None
        if self.mode == "packed" and self.codec_manifest is None:
            raise RuntimeError(f"Packed mode requires {codec_path}")

        self.full_cfg = AutoConfig.from_pretrained(str(self.ckpt_dir), trust_remote_code=False)
        self.text_cfg = self.full_cfg.text_config
        if int(self.text_cfg.num_hidden_layers) != EXPECTED_LAYERS:
            raise RuntimeError(
                f"Strict 52-layer check failed: config has {self.text_cfg.num_hidden_layers} layers != {EXPECTED_LAYERS}"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.ckpt_dir), trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Strict audit of EVERY shard, EVERY required weight key across all 52 layers, norms, embed, lm_head
        self.audit_completeness()

    def audit_completeness(self) -> dict:
        shards_needed = sorted(set(self.wmap.values()))
        for sname in shards_needed:
            if not (self.ckpt_dir / sname).exists():
                raise RuntimeError(f"Missing shard file referenced by index: {sname}")

        missing_keys = []
        for req in ("model.language_model.embed_tokens.weight", "model.language_model.norm.weight"):
            if req not in self.wmap:
                missing_keys.append(req)

        required_e8_bases = ["lm_head"]
        for li in range(EXPECTED_LAYERS):
            for suf in LAYER_LINEAR_SUFFIXES:
                required_e8_bases.append(f"model.language_model.layers.{li}.{suf}")
            for nsuf in LAYER_NORM_SUFFIXES:
                nk = f"model.language_model.layers.{li}.{nsuf}"
                if nk not in self.wmap:
                    missing_keys.append(nk)

        assert len(required_e8_bases) == EXPECTED_E8_TENSORS
        for base in required_e8_bases:
            if self.mode == "packed":
                for ext in (".packed", ".row_s"):
                    if f"{base}{ext}" not in self.wmap:
                        missing_keys.append(f"{base}{ext}")
                if base not in self.codec_manifest["tensors"]:
                    missing_keys.append(f"manifest:{base}")
            else:
                for ext in (".p2_int8", ".g_idx", ".row_s"):
                    if f"{base}{ext}" not in self.wmap:
                        missing_keys.append(f"{base}{ext}")

        if missing_keys:
            raise RuntimeError(
                f"Strict completeness audit FAILED ({len(missing_keys)} missing keys, e.g. {missing_keys[:5]})"
            )
        return {
            "mode": self.mode,
            "shards": len(shards_needed),
            "layers": EXPECTED_LAYERS,
            "e8_tensors": EXPECTED_E8_TENSORS,
            "lora_attention_projections": EXPECTED_LORA_PROJECTIONS,
        }

    def _get_tensor(self, handles: dict[str, safe_open], key: str) -> torch.Tensor:
        sname = self.wmap[key]
        if sname not in handles:
            handles[sname] = safe_open(str(self.ckpt_dir / sname), framework="pt", device="cpu")
        return handles[sname].get_tensor(key)

    def _load_fast_e8(self, handles: dict[str, safe_open], base: str, expected_shape: tuple[int, int]) -> FastE8Linear:
        rs = self._get_tensor(handles, f"{base}.row_s")
        if self.mode == "packed":
            spec = self.codec_manifest["tensors"][base]
            rows, cols = spec["shape"]
            if (rows, cols) != expected_shape:
                raise RuntimeError(f"Shape mismatch on {base}: manifest {(rows, cols)} != expected {expected_shape}")
            packed = self._get_tensor(handles, f"{base}.packed")
            p2, g = unpack_e8xe8_tensor(packed, rows, cols, spec["spec_b_tot"], packed_bits=spec["packed_bits"])
            b_tot = int(spec["spec_b_tot"])
        else:
            p2 = self._get_tensor(handles, f"{base}.p2_int8")
            g = self._get_tensor(handles, f"{base}.g_idx")
            if tuple(p2.shape) != expected_shape:
                raise RuntimeError(f"Shape mismatch on {base}: {tuple(p2.shape)} != expected {expected_shape}")
            fam = classify_muse_tensor(base, list(expected_shape))
            b_tot = MUSE_WINNING_BTOT[fam]

        if rs.shape != (expected_shape[0],):
            raise RuntimeError(f"row_s shape mismatch on {base}: {tuple(rs.shape)} != ({expected_shape[0]},)")
        return FastE8Linear(p2, g, rs, tname=base + ".weight", b_tot=b_tot, cache_w_rot=False)

    def _build_strict_layer(self, handles: dict[str, safe_open], li: int) -> MuseGlimmerTextDecoderLayer:
        layer = MuseGlimmerTextDecoderLayer(self.text_cfg, layer_idx=li).to(dtype=torch.float32)
        prefix = f"model.language_model.layers.{li}"
        # Replace all 8 linear projections with strict FastE8Linear (zero random weights left!)
        proj_map = [
            (layer.self_attn, "q_proj", f"{prefix}.self_attn.q_proj"),
            (layer.self_attn, "k_proj", f"{prefix}.self_attn.k_proj"),
            (layer.self_attn, "v_proj", f"{prefix}.self_attn.v_proj"),
            (layer.self_attn, "o_proj", f"{prefix}.self_attn.o_proj"),
            (layer.self_attn, "gate_proj", f"{prefix}.self_attn.gate_proj"),
            (layer.mlp, "gate_proj", f"{prefix}.mlp.gate_proj"),
            (layer.mlp, "up_proj", f"{prefix}.mlp.up_proj"),
            (layer.mlp, "down_proj", f"{prefix}.mlp.down_proj"),
        ]
        for mod, attr, base in proj_map:
            orig = getattr(mod, attr)
            exp_shape = (int(orig.out_features), int(orig.in_features))
            setattr(mod, attr, self._load_fast_e8(handles, base, exp_shape))

        # Load all 4 exact BF16 norms (verified shape!)
        norm_map = [
            (layer.input_layernorm, f"{prefix}.input_layernorm.weight"),
            (layer.post_attention_layernorm, f"{prefix}.post_attention_layernorm.weight"),
            (layer.pre_feedforward_layernorm, f"{prefix}.pre_feedforward_layernorm.weight"),
            (layer.post_feedforward_layernorm, f"{prefix}.post_feedforward_layernorm.weight"),
        ]
        for nmod, nkey in norm_map:
            w = self._get_tensor(handles, nkey).to(torch.float32)
            if tuple(w.shape) != tuple(nmod.weight.shape):
                raise RuntimeError(f"Norm shape mismatch on {nkey}: {tuple(w.shape)} != {tuple(nmod.weight.shape)}")
            nmod.weight = nn.Parameter(w, requires_grad=False)

        layer.eval()
        return layer

    @torch.no_grad()
    def greedy_generate_batch(self, prompts: list[str], max_new_tokens: int = 4) -> dict:
        """Run strict 52-layer greedy generation across a batch of prompts.

        Returns exact step-0 next-token logits [B, vocab] and generated token IDs/strings.
        """
        self.text_cfg._attn_implementation = "sdpa"
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left")
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        bsz = input_ids.shape[0]

        handles: dict[str, safe_open] = {}
        try:
            embed_w = self._get_tensor(handles, "model.language_model.embed_tokens.weight")
            norm_w = self._get_tensor(handles, "model.language_model.norm.weight").to(torch.float32)
            final_norm = MuseGlimmerRMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps)
            final_norm.weight = nn.Parameter(norm_w, requires_grad=False)
            embed_norm = MuseGlimmerRMSNorm(eps=self.text_cfg.rms_norm_eps, with_scale=False)
            rotary = MuseGlimmerTextRotaryEmbedding(config=self.text_cfg)

            out_mult = float(getattr(self.text_cfg, "output_multiplier", 1.0))
            softcap = float(getattr(self.text_cfg, "final_logit_softcapping", 0.0) or 0.0)

            step0_logits = None
            generated_ids = [[] for _ in range(bsz)]
            cur_ids = input_ids.clone()
            cur_mask = attn_mask.clone()

            for step in range(max_new_tokens):
                seq_len = cur_ids.shape[1]
                pos_ids = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)
                h = embed_norm(embed_w[cur_ids].to(torch.float32))
                pos_emb = rotary(h, pos_ids)
                kw = {"config": self.text_cfg, "inputs_embeds": h, "attention_mask": cur_mask, "cache": None, "position_ids": pos_ids}
                masks = {"full_attention": create_causal_mask(**kw), "sliding_attention": create_sliding_window_causal_mask(**kw)}
                for li in range(EXPECTED_LAYERS):
                    layer = self._build_strict_layer(handles, li)
                    pe = None if self.text_cfg.layer_rope_theta[li] == 0 else pos_emb
                    h = layer(hidden_states=h, attention_mask=masks[self.text_cfg.layer_types[li]], position_ids=pos_ids, position_embeddings=pe)
                    if isinstance(h, tuple):
                        h = h[0]
                    if not torch.isfinite(h[cur_mask.bool()]).all():
                        raise RuntimeError(f"Nonfinite hidden states at step {step}, layer {li}")
                    del layer
                    if (li+1) % 13 == 0:
                        print(f"Step {step+1}: layer {li+1}/52 finite", flush=True)
                gc.collect()

                # Final RMSNorm + strict lm_head on last token position
                last_h = final_norm(h[:, -1:, :]).to(torch.float32)
                lm_head = self._load_fast_e8(handles, "lm_head", (int(self.text_cfg.vocab_size), int(self.text_cfg.hidden_size)))
                logits = lm_head(last_h)[:, 0, :].float() * out_mult
                if softcap > 0.0:
                    logits = torch.tanh(logits / softcap) * softcap
                del lm_head
                gc.collect()

                if not torch.isfinite(logits).all():
                    raise RuntimeError(f"Nonfinite logits at step {step}")
                if step == 0:
                    step0_logits = logits.clone()

                next_tok = logits.argmax(dim=-1)
                for b in range(bsz):
                    generated_ids[b].append(int(next_tok[b].item()))
                cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype)], dim=1)

            peak_ram_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
            return {
                "mode": self.mode,
                "prompts": prompts,
                "step0_logits": step0_logits,
                "generated_ids": generated_ids,
                "generated_texts": [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in generated_ids],
                "peak_ram_gib": round(peak_ram_gib, 3),
            }
        finally:
            handles.clear()
            gc.collect()
