"""Build a held-out LIBERO-Para slice from the upstream metadata CSV."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).with_name("instructions.jsonl")


def normalized(text):
    return " ".join(text.casefold().split()).rstrip(".?!")


def build_slice(stream, rows, limit=None, seed=0):
    """Select only Goal tasks in our test split. Never use eval indices as task IDs."""
    targets = {
        row["instruction"]: row
        for row in rows
        if row["kind"] == "canonical" and row["suite"] == "libero_goal" and row["split"] == "test"
    }
    excluded = {normalized(row["instruction"]) for row in rows}
    reader = csv.DictReader(stream)
    required = {"original_instruction", "new_instruction"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"missing LIBERO-Para columns: {sorted(required)}")

    candidates = {}
    for item in reader:
        if None in item or not all((item[k] or "").strip() for k in required):
            raise ValueError(f"malformed CSV record near line {reader.line_num}")
        original = item["original_instruction"].strip()
        if original not in targets:
            continue
        text = item["new_instruction"].strip()
        key = normalized(text)
        if key in excluded:
            continue
        if key in candidates:
            if candidates[key]["task"] != targets[original]["task"]:
                raise ValueError("conflicting tasks for one paraphrase")
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        candidates[key] = dict(
            targets[original],
            id=f"para-{digest}",
            instruction=text,
            kind="en",
            slot_source="task",
            source="LIBERO-Para",
            source_line=reader.line_num,
        )

    if not candidates:
        raise ValueError("no eligible paraphrases matched held-out tasks")
    if limit is not None and not 1 <= limit <= len(candidates):
        raise ValueError(f"limit must be between 1 and {len(candidates)}")

    # Fixed ranks make successively larger runs nested subsets.
    def rank(row):
        return hashlib.sha256(f"{seed}/{row['id']}".encode("utf-8")).digest()

    selected = sorted(candidates.values(), key=rank)[:limit]
    tasks = {row["task"] for row in selected}
    controls = [row for row in targets.values() if row["task"] in tasks]
    return controls + selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Number of paraphrases, excluding controls")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        selected = build_slice(stream, rows, args.limit, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    print(f"Wrote {len(selected)} rows including canonical controls to {args.output}")


if __name__ == "__main__":
    main()
