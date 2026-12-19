"""Offline Qwen instruction rewriting. The model never sees task or label fields."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Callable

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FIELDS = ("action", "object", "relation", "reference", "destination")
SYSTEM = {
    "plain": (
        "你是机器人指令翻译器。把输入翻译为一句英文祈使句，保留动作、对象、位置和目标。"
        "只输出英文，不要中文、引号或解释。Translate to English only."
    ),
    "structured": (
        "将机器人的指令解析为英文 JSON。只输出 JSON，物品名和位置都要翻译成英文。"
        "Parse a single robot instruction. Return only a JSON object with exactly "
        'these five string keys in this order: "action", "object", "relation", '
        '"reference", "destination". Use lowercase English. action is place, open, '
        "close, turn_on or turn_off. object is the manipulated noun phrase without "
        "a leading article. relation (on or next to) and reference (noun phrase "
        "without leading article) locate the object before motion. destination is "
        "the complete goal phrase beginning with in the, on the or on top of the. "
        'Use "" for absent fields. Never add details that were not requested.\n'
        "Example: 把红笔放在书上。\n"
        '{"action":"place","object":"red pen","relation":"","reference":"","destination":"on the book"}\n'
        "Example: 把水壶旁边的杯子放进盒子里。\n"
        '{"action":"place","object":"cup","relation":"next to","reference":"kettle","destination":"in the box"}'
    ),
}


def rows_from(path: Path, split: str) -> list[dict]:
    rows, ids = [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("id"), str) or not row["id"].strip() or row["id"] in ids:
                raise ValueError(f"{path}:{n}: missing or duplicate id")
            ids.add(row["id"])
            if row.get("split") not in ("train", "dev", "test"):
                raise ValueError(f"{path}:{n}: invalid split")
            if split == "all" or row["split"] == split:
                if not isinstance(row.get("instruction"), str) or not row["instruction"].strip():
                    raise ValueError(f"{path}:{n}: missing instruction")
                rows.append(row)
    if not rows:
        raise ValueError(f"no rows in {path} for split={split}")
    return rows


def _noun(text: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9 '-]{0,79}", text)) and not text.startswith(
        ("a ", "an ", "the ")
    )


def validate_slots(slots: dict) -> dict:
    """Check grammar, not semantic correctness. Never substitute known answers."""
    if not isinstance(slots, dict) or set(slots) != set(FIELDS):
        raise ValueError("expected exactly five slots")
    if not all(isinstance(v, str) for v in slots.values()):
        raise ValueError("slots must be strings")
    slots = {k: " ".join(slots[k].lower().split()) for k in FIELDS}
    action, obj, rel, ref, dest = (slots[k] for k in FIELDS)
    if action not in ("place", "open", "close", "turn_on", "turn_off") or not _noun(obj):
        raise ValueError("invalid action or object")
    if rel or ref:
        if rel not in ("on", "next to") or not _noun(ref):
            raise ValueError("invalid relation/reference pair")
    if action == "place":
        target = re.fullmatch(r"(?:in|on|on top of) the (.+)", dest)
        if not target or not _noun(target.group(1)):
            raise ValueError("missing or invalid place destination")
    elif dest:
        raise ValueError("only place accepts a destination")
    return slots


def _unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return dict(pairs)


def parse_slots(raw: str) -> dict:
    return validate_slots(json.loads(raw, object_pairs_hook=_unique_keys))


def render_prompt(slots: dict) -> str:
    s = validate_slots(slots)
    obj = "the " + s["object"]
    if s["relation"]:
        obj += f" {s['relation']} the {s['reference']}"
    if s["action"] != "place":
        return f"{s['action'].replace('_', ' ')} {obj}"
    dest = s["destination"]
    if s["relation"] or dest == "in the basket":
        return f"pick up {obj} and place it {dest}"
    return f"put {obj} {dest}"


def rewrite(instruction: str, mode: str, generate: Callable[[str], str]) -> dict:
    if mode not in SYSTEM:
        raise ValueError(f"invalid rewrite mode: {mode}")
    start = time.perf_counter()
    raw = generate(instruction).strip()  # runtime errors (e.g. OOM) must abort the run
    slots = None
    try:
        if mode == "structured":
            slots = parse_slots(raw)
            prompt = render_prompt(slots)
        else:
            if not raw.isascii() or not raw.isprintable() or not re.search(r"[a-zA-Z]", raw):
                raise ValueError("expected a single English line")
            prompt = raw
        error = None
    except ValueError as exc:
        prompt, error = instruction, str(exc)
    return dict(
        instruction=instruction,
        prompt=prompt,
        mode=mode,
        ok=error is None,
        slots=slots,
        raw=raw,
        error=error,
        latency_ms=(time.perf_counter() - start) * 1000,
    )


def chat_tokens(tokenizer, instruction: str, mode: str) -> list[int]:
    suffix = "\nEnglish translation:" if mode == "plain" else "\nEnglish JSON:"
    messages = [
        {"role": "system", "content": SYSTEM[mode]},
        {"role": "user", "content": instruction + suffix},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def add_common_args(parser):
    parser.add_argument("--data", type=Path, default=Path("data/instructions.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--offline", action="store_true", help="Only use local model files")


def load_base(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible, use --device cpu for a small smoke test")
    use_bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=args.offline, dtype=torch.bfloat16 if use_bf16 else torch.float32
    ).to(args.device)
    return tokenizer, model


def make_generator(args):
    import torch
    from transformers import GenerationConfig

    if args.adapter and not (args.adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing local adapter in {args.adapter}")
    tokenizer, model = load_base(args)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
    model.eval()
    # Do not inherit the sampling parameters or repetition penalty from the chat model.
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=128,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
    )

    @torch.inference_mode()
    def generate(instruction):
        tokens = chat_tokens(tokenizer, instruction, args.mode)
        ids = torch.tensor([tokens], device=args.device)
        output = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=config,
            use_model_defaults=False,
        )
        return tokenizer.decode(output[0, len(tokens) :].tolist(), skip_special_tokens=True)

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--mode", choices=tuple(SYSTEM), required=True)
    parser.add_argument("--split", choices=("train", "dev", "test", "all"), default="test")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.adapter and args.mode != "structured":
        parser.error("structured LoRA must use --mode structured")
    if args.output.exists():
        parser.error(f"choose a fresh output path: {args.output}")
    rows = rows_from(args.data, args.split)
    generate = make_generator(args)
    results = []
    for row in rows:
        result = rewrite(row["instruction"], args.mode, generate)
        result.update(
            id=row["id"], model=args.model, adapter=str(args.adapter) if args.adapter else None
        )
        results.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for result in results:
            print(json.dumps(result, ensure_ascii=False), file=stream)
    print(f"{args.output} rows={len(results)} fallback={sum(not r['ok'] for r in results)}")


if __name__ == "__main__":
    main()
