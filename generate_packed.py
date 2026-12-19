"""Generate text with the strict 52-layer Honey CPU loader."""
import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", action="append", required=True,
                        help="Raw text. Repeat for a left-padded batch.")
    parser.add_argument("--max-new-tokens", type=int, default=2)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not all(prompt.strip() for prompt in args.prompt):
        parser.error("empty prompts are unsupported")

    from mini3.honey_strict_loader import StrictHoney52LLoader

    started = time.monotonic()
    model = StrictHoney52LLoader(args.checkpoint, mode="packed")
    lengths = [len(ids) for ids in model.tokenizer(args.prompt)["input_ids"]]
    print(json.dumps(dict(model.audit_completeness(), prompt_lengths=lengths)), flush=True)
    result = model.greedy_generate_batch(args.prompt, max_new_tokens=args.max_new_tokens)
    result["step0_top_logits"] = result.pop("step0_logits").amax(dim=-1).tolist()
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
