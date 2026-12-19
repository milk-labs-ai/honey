"""Prepare FineSwarms-Math SFT dataset for meta-models/Muse-Glimmer-1.5-30B.

Reuses the exact problem-disjoint train/val splits from data/fineswarms_qwen4_sft/
and verifies Muse-Glimmer tokenizer + chat_template.jinja + assistant_only_loss mask.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B"
REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
OUT_DIR = Path("data/fineswarms_muse_sft")
PARQUET_PATH = Path("data/fineswarms_qwen4_sft/train-00000-of-00001.parquet")


def build_assistant_only_labels(tok, messages: list[dict], max_seq_len: int) -> tuple[list[int], list[int]]:
    """Native assistant-only loss mask using Muse-Glimmer's chat_template.jinja."""
    out = tok.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    full_ids = list(out["input_ids"])[:max_seq_len]
    mask = list(out["assistant_masks"])[:max_seq_len]
    labels = [tid if m == 1 else -100 for tid, m in zip(full_ids, mask)]
    return full_ids, labels


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(REPO_ID, revision=REV)
    print(f"Loaded Muse-Glimmer tokenizer: vocab={len(tok)}, bos={tok.bos_token_id}, eos={tok.eos_token_id}")

    # Load existing problem-disjoint train/val splits
    q_train = json.loads(Path("data/fineswarms_qwen4_sft/split_16k_train.json").read_text())
    q_val = json.loads(Path("data/fineswarms_qwen4_sft/split_16k_val.json").read_text())
    tbl = pq.read_table(PARQUET_PATH)
    msgs_col = tbl["messages"]

    # Measure token lengths under Muse-Glimmer tokenizer for train & val splits
    train_rows, val_rows = [], []
    for name, src_list, dst_list in [("train", q_train, train_rows), ("val", q_val, val_rows)]:
        for item in src_list:
            idx = item["row_idx"] if isinstance(item, dict) else int(item)
            msgs = msgs_col[idx].as_py()
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            if len(ids) <= 16384:
                dst_list.append({"row_idx": idx, "muse_tokens": len(ids)})

    # Verify assistant-only loss mask on first 3 val transcripts
    for rec in val_rows[:3]:
        msgs = msgs_col[rec["row_idx"]].as_py()
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        ids, labels = build_assistant_only_labels(tok, msgs, max_seq_len=10240)
        n_sup = sum(1 for x in labels if x != -100)
        assert n_sup > 0, "Zero supervised assistant tokens!"
        print(f"  [Mask OK] row={rec['row_idx']} len={len(ids)} supervised_assistant_toks={n_sup} ({100*n_sup/len(ids):.1f}%)")

    (OUT_DIR / "split_16k_train.json").write_text(json.dumps(train_rows, indent=2))
    (OUT_DIR / "split_16k_val.json").write_text(json.dumps(val_rows, indent=2))
    n10k_tr = sum(1 for r in train_rows if r["muse_tokens"] <= 10240)
    n10k_va = sum(1 for r in val_rows if r["muse_tokens"] <= 10240)
    print(f"Saved Muse-Glimmer FineSwarms splits: {len(train_rows)} train / {len(val_rows)} val <= 16k ({n10k_tr} train / {n10k_va} val <= 10k)")


if __name__ == "__main__":
    main()
