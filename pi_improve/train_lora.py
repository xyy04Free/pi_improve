"""Train a Qwen slot parser on train examples only, one sequence per microbatch."""

from __future__ import annotations

import argparse
import hashlib
import json
import random

from .language import add_common_args, chat_tokens, load_base, rows_from, validate_slots


def encode_example(tokenizer, row: dict) -> tuple[list[int], list[int]]:
    prefix = chat_tokens(tokenizer, row["instruction"], "structured")
    target = json.dumps(validate_slots(row["slots"]), ensure_ascii=False, separators=(",", ":"))
    answer = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(answer) > 512:
        raise ValueError(f"{row['id']}: chat exceeds 512 tokens, refusing to truncate labels")
    return prefix + answer, [-100] * len(prefix) + answer


def train(args, rows):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tokenizer, base = load_base(args)
    examples = [encode_example(tokenizer, row) for row in rows]
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    model.train()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    losses = []
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        epoch_loss = 0.0
        for start in range(0, len(examples), args.accumulate):
            group = examples[start : start + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            for ids, labels in group:
                loss = model(
                    input_ids=torch.tensor([ids], device=args.device),
                    labels=torch.tensor([labels], device=args.device),
                ).loss
                (loss / len(group)).backward()
                epoch_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        losses.append(epoch_loss / len(examples))
        print(f"epoch {epoch + 1} mean_example_loss={losses[-1]:.5f}")
    args.output.mkdir(exist_ok=False, parents=True)
    model.save_pretrained(str(args.output), safe_serialization=True)
    manifest = {
        "args": vars(args),
        "train_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "train_rows": len(rows),
        "mean_example_loss": losses,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if args.device == "cuda" else None
        ),
    }
    (args.output / "training.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if args.epochs < 1 or args.accumulate < 1 or not 0 < args.lr < 1:
        parser.error("epochs and accumulate must be positive, lr must be between 0 and 1")
    if args.output.exists():
        parser.error(f"choose a fresh output directory: {args.output}")
    train(args, rows_from(args.data, "train"))


if __name__ == "__main__":
    main()
