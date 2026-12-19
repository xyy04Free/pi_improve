"""Make episode plans, validate prompt caches and store atomic checkpoints."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .language import rows_from
from .simulator import BUDGETS


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_cache(path):
    indexed = {}
    signatures = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item["id"] in indexed:
            raise ValueError(f"Duplicate cache entry: {item['id']}")
        if (
            type(item["ok"]) is not bool
            or not isinstance(item["prompt"], str)
            or not item["prompt"].strip()
            or item["mode"] not in {"plain", "structured"}
            or (not item["ok"] and item["prompt"] != item["instruction"])
        ):
            raise ValueError(f"Invalid cached prompt: {item['id']}")
        signatures.add((item["model"], item.get("adapter"), item["mode"]))
        indexed[item["id"]] = item
    if len(signatures) != 1:
        raise ValueError("Expected a single non-empty cache with consistent model, mode and adapter")
    return indexed


def make_plan(data, split, ids, trials, start, seed, cache=None, limit=None, max_steps=None):
    if not (trials >= 1 and start >= 0 and start + trials <= 50 and 0 <= seed <= 2**32 - 51):
        raise ValueError("Expected nonnegative seed and a subset of the 50 initial states")
    if (limit is not None and limit < 1) or (max_steps is not None and max_steps < 1):
        raise ValueError("Limits must be positive")
    rows = rows_from(data, split)
    if ids:
        chosen = set(ids)
        rows = [r for r in rows if r["id"] in chosen]
        if len(rows) != len(chosen):
            raise ValueError("Unknown instruction id for this split")
    cached = read_cache(cache) if cache else None
    jobs = []
    for row in rows[:limit]:
        uid = row["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", uid):
            raise ValueError(f"Unsafe id: {uid}")
        if row["suite"] == "libero_cf_object" and row.get("target") not in (0, 1):
            raise ValueError("Missing target condition")
        text = row["instruction"]
        item = {}
        if cached is not None:
            item = cached.get(uid)
            if item is None or item["instruction"] != text:
                raise ValueError(f"Missing or stale cache entry: {uid}")
        for state in range(start, start + trials):
            jobs.append(
                dict(
                    id=uid,
                    suite=row["suite"],
                    task=row["task"],
                    kind=row["kind"],
                    instruction=text,
                    prompt=item.get("prompt", text),
                    target=row.get("target"),
                    state=state,
                    seed=seed + state,
                    max_steps=max_steps or BUDGETS[row["suite"]],
                    name=f"{uid}_{state:02d}",
                    fallback=item.get("ok") is False,
                )
            )
    if len({j["suite"].startswith("libero_cf_") for j in jobs}) != 1:
        raise ValueError("Run the two LIBERO forks in separate processes")
    return jobs


def open_run(out, manifest):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.exists():
        if load(path) != manifest:
            raise ValueError(
                f"Experiment changed. Choose a new --out instead of mixing results in {out}"
            )
    else:
        if any(out.iterdir()):
            raise ValueError(f"Not an empty run directory: {out}")
        dump(path, manifest)
    return [job for job in manifest["jobs"] if not (out / (job["name"] + ".json")).exists()]
