"""Build paired target swaps from a pinned VLA-CF checkout."""

import argparse
import json
from pathlib import Path


def paired_targets(conditions):
    for key, pair in sorted(conditions.items()):
        suite, name = key.split("/")
        task = Path(name).stem
        number, original = task.split("-", 1)
        if suite != "libero_cf_object" or len(pair) != 2:
            raise ValueError(f"Unexpected task: {key}")
        for target, condition in enumerate(pair):
            predicate, subject, zone = condition.split()
            if predicate != "in" or zone != "basket_1_contain_region" or not subject.endswith("_1"):
                raise ValueError(f"Unexpected predicate: {condition}")
            obj = subject[:-2].replace("_", " ")
            prompt = f"pick up the {obj} and place it in the basket"
            if (prompt == original.replace("_", " ")) != (target == 0):
                raise ValueError(f"Check CF goal ordering: {key}")
            yield dict(
                id=f"cf{number}-{target}",
                suite=suite,
                task=task,
                split="test",
                kind=("cf", "control")[target],
                target=target,
                instruction=prompt,
                slots=dict(
                    action="place", object=obj, destination="in the basket", relation="", reference=""
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".vendor/vla-cf"))
    parser.add_argument("--output", type=Path, default=Path("runs/cf.jsonl"))
    args = parser.parse_args()
    source = args.root / "libero/libero/conditions/libero_cf_object.json"
    rows = list(paired_targets(json.loads(source.read_text(encoding="utf-8"))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    print(f"{len(rows)} instructions, {len(rows) // 2} matched scenes")


if __name__ == "__main__":
    main()
