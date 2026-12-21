"""Stream the verified Honey v1 text checkpoint to an interoperable Muse Glimmer GGUF."""

import argparse
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import gguf
import numpy as np

from .packed import CENTROIDS, MODEL_ID, PackedWeights, signs

Q = gguf.GGMLQuantizationType
NAMES = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
    "self_attn.gate_proj": "attn_gate", "mlp.gate_proj": "ffn_gate",
    "mlp.down_proj": "ffn_down", "mlp.up_proj": "ffn_up",
}
NORMS = {
    "input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm",
}
EMBED = "model.language_model.embed_tokens.weight"


@lru_cache(maxsize=1)
def _inverse():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "inverse.so"
        kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-fPIC", kind,
                        str(Path(__file__).with_name("inverse.c")), "-lm", "-o", str(lib)], check=True)
        function = ct.CDLL(str(lib)).honey_inverse
        function.restype = None
        function.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
        return function


def restore(reader, key, start, end):
    q, g, scales = reader.decode(key, start, end)
    shape = q.shape
    if shape[1] % 512 or q.size >= 2**31:
        raise ValueError(f"Invalid tile for {key}")
    direction = signs(key + ".weight", shape[1])
    table = np.array(CENTROIDS[reader.specs[key]["k_g"]], dtype=np.float32)
    out = np.empty(shape, dtype=np.float32)
    _inverse()(q.ctypes.data, g.ctypes.data, scales.ctypes.data, table.ctypes.data,
               direction.ctypes.data, *shape, out.ctypes.data)
    return out


def metadata(writer, reader):
    c = reader.config["text_config"]
    writer.add_name("Honey 30B Muse Glimmer 1.5 E8 re-quantized")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_block_count(c["num_hidden_layers"])
    writer.add_context_length(c["max_position_embeddings"])
    writer.add_embedding_length(c["hidden_size"])
    writer.add_feed_forward_length(c["intermediate_size"])
    writer.add_head_count(c["num_attention_heads"])
    writer.add_head_count_kv(c["num_key_value_heads"])
    writer.add_key_length(c["head_dim"])
    writer.add_value_length(c["head_dim"])
    writer.add_rope_freq_base(c["rope_parameters"]["rope_theta"])
    writer.add_layer_norm_rms_eps(c["rms_norm_eps"])
    writer.add_sliding_window(c["sliding_window"])
    writer.add_sliding_window_pattern([s == "sliding_attention" for s in c["layer_types"]])
    writer.add_logit_scale(c["output_multiplier"])
    writer.add_final_logit_softcapping(c["final_logit_softcapping"])
    tokenizer = json.loads((reader.root / "tokenizer.json").read_text())
    bpe = tokenizer["model"]
    tokens = [None] * c["vocab_size"]
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for text, i in bpe["vocab"].items():
        tokens[i] = text
    for extra in tokenizer["added_tokens"]:
        i = extra["id"]
        tokens[i] = extra["content"]
        types[i] = gguf.TokenType.CONTROL if extra["special"] else gguf.TokenType.USER_DEFINED
    if None in tokens:
        raise ValueError("Incomplete tokenizer")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("llama4")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges([" ".join(pair) for pair in bpe["merges"]])
    writer.add_bos_token_id(c["bos_token_id"])
    writer.add_eos_token_id(c["eos_token_id"])
    writer.add_pad_token_id(c["pad_token_id"])
    writer.add_eot_token_id(tokens.index("<|eot|>"))
    writer.add_add_bos_token(True)
    writer.add_add_sep_token(False)
    writer.add_chat_template((reader.root / "chat_template.jinja").read_text())


def plan(reader):
    c = reader.config["text_config"]
    yield "token_embd", EMBED, Q.Q8_0, reader.arrays[EMBED].shape
    for i in range(c["num_hidden_layers"]):
        src = f"model.language_model.layers.{i}."
        dst = f"blk.{i}."
        for key, name in NORMS.items():
            yield dst + name, src + key + ".weight", Q.F32, (c["hidden_size"],)
        # Absorb Glimmer's query multiplier into llama.cpp's per-head norms.
        for kind, scale in (("q", c["qk_scale_factor"]), ("k", 1.0)):
            yield dst + f"attn_{kind}_norm", scale, Q.F32, (c["head_dim"],)
        for key, name in NAMES.items():
            yield dst + name, src + key, Q.Q4_0, reader.specs[src + key]["shape"]
    yield "output_norm", "model.language_model.norm.weight", Q.F32, (c["hidden_size"],)
    yield "output", "lm_head", Q.Q8_0, reader.specs["lm_head"]["shape"]


def rows_to_gguf(reader, key, start, end, qtype):
    if key == EMBED:
        data = reader.bf16(key, slice(start, end))
    else:
        data = restore(reader, key, start, end)
        if key.endswith((".q_proj", ".k_proj")):
            # GGML expects interleaved RoPE pairs per head instead of split halves.
            d = reader.config["text_config"]["head_dim"]
            data = data.reshape(-1, 2, d // 2, data.shape[1]).swapaxes(1, 2).reshape(data.shape)
    return gguf.quants.quantize(data, qtype)


def convert(reader, dest):
    writer = gguf.GGUFWriter(dest, "muse-glimmer")
    try:
        metadata(writer, reader)
        tensors = list(plan(reader))
        if len(tensors) != 731:
            raise ValueError("Expected all 52 text layers and the output head")
        for name, _, kind, shape in tensors:
            block, size = gguf.GGML_QUANT_SIZES[kind]
            writer.add_tensor_info(name + ".weight", shape, np.dtype(np.float32),
                                   int(np.prod(shape)) // block * size, raw_dtype=kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for name, key, kind, shape in tensors:
            if kind == Q.F32:
                if isinstance(key, str):
                    data = reader.bf16(key)
                    if key.endswith("layernorm.weight"):
                        data += 1
                else:
                    data = np.full(shape, key, dtype=np.float32)
                writer.write_tensor_data(data)
            else:
                # Row blocks are head aligned and their byte lengths are multiples of 32.
                stream = writer.fout[0]
                writer.write_padding(stream, stream.tell())
                initial = stream.tell()
                info = writer.tensors[0].pop(name + ".weight")
                for start in range(0, shape[0], 1024):
                    stop = min(start + 1024, shape[0])
                    rows_to_gguf(reader, key, start, stop, kind).tofile(stream)
                if stream.tell() - initial != info.nbytes:
                    raise ValueError(f"Wrong byte count for {name}")
                writer.write_padding(stream, info.nbytes)
            if name.endswith(".ffn_up") or name in {"token_embd", "output"}:
                print(f"Wrote {name}", flush=True)
    finally:
        writer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", nargs="?", default=MODEL_ID, help="Verified local checkpoint or pinned Hub ID")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Output already exists")
    reader = PackedWeights(args.source, workers=args.workers, local_files_only=args.offline)
    try:
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            result = Path(tmp) / "honey.gguf"
            convert(reader, result)
            os.link(result, args.out)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
