"""Strict paired evaluation of completed rollouts or offline Qwen caches."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from .experiment import load, read_cache
from .language import rows_from


def language_metrics(data, split, cache_path):
    cache = read_cache(cache_path)
    rows = rows_from(data, split)
    scores = []
    for row in rows:
        out = cache.get(row["id"])
        if out is None or out["instruction"] != row["instruction"]:
            raise ValueError(f"Missing or stale cache entry: {row['id']}")
        if out["mode"] == "structured" and row.get("slot_source") != "task" and row.get("slots"):
            scores.append(out["ok"] and out["slots"] == row["slots"])
    selected = [cache[row["id"]] for row in rows]
    return {
        "rows": len(rows),
        "fallback": sum(not r["ok"] for r in selected),
        "exact_slots": mean(scores) if scores else None,
        "labels": len(scores),
        "mean_ms": mean(r["latency_ms"] for r in selected),
    }


def read_run(directory):
    manifest = load(directory / "manifest.json")
    if manifest["backend"] != "policy":
        raise ValueError("Smoke checks do not measure policy performance")
    results = {}
    for job in manifest["jobs"]:
        path = directory / (job["name"] + ".json")
        if not path.is_file():
            raise ValueError(f"Incomplete run, resume first: {path}")
        record = load(path)
        if record["status"] != "ok" or type(record["success"]) is not bool:
            raise ValueError(f"Invalid result: {path}")
        key = (
            job["suite"],
            job["task"],
            job["id"],
            job["state"],
            job["seed"],
            job["target"],
            job["instruction"],
            job["kind"],
            job["max_steps"],
        )
        if key in results:
            raise ValueError("Duplicate episode")
        results[key] = {**job, **record}
    if not results:
        raise ValueError("Empty run")
    return manifest, results


def paired_runs(directories):
    reference, ref_cases = read_run(directories[0])
    runs = [ref_cases]
    for directory in directories[1:]:
        manifest, entries = read_run(directory)
        if manifest.get("server", {}).get("checkpoint") != reference.get("server", {}).get("checkpoint"):
            raise ValueError(f"{directory}: inconsistent policy checkpoint")
        for key in ("protocol", "split", "data_sha256", "simulator", "replan", "code"):
            if manifest[key] != reference[key]:
                raise ValueError(f"{directory}: inconsistent {key}")
        if ref_cases.keys() != entries.keys():
            raise ValueError(f"{directory}: unmatched episodes")
        for key in entries:
            if entries[key]["initial_sha256"] != ref_cases[key]["initial_sha256"]:
                raise ValueError(f"{directory}: different initial state at {key}")
        runs.append(entries)
    return runs


def percent(rows, key):
    return f"{100 * mean(r[key] for r in rows):.1f}" if key in rows[0] else "—"


def paired_goal_rate(run):
    """How often did the policy solve BOTH goals from exactly the same scene?"""
    scenes = {}
    for row in run.values():
        key = (row["task"], row["state"], row["seed"])
        scenes.setdefault(key, {})[row["target"]] = row
    pairs = [pair for pair in scenes.values() if set(pair) == {0, 1}]
    if any(p[0]["initial_sha256"] != p[1]["initial_sha256"] for p in pairs):
        raise ValueError("CF control and alternate target started in different states")
    return len(pairs), sum(
        all(r["success"] and not r["other_success"] for r in p.values()) for p in pairs
    )


def report(directories):
    runs = paired_runs(directories)
    lines = [
        "| Run | Kind | N | SR % | Δ pp | W/L | Touch % | Other SR % | Fallback | Mean steps | p50/p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    kinds = sorted({r["kind"] for r in runs[0].values()})
    for path, run in zip(directories, runs):
        for kind in ["all", *kinds]:
            keys = [k for k, r in run.items() if kind == "all" or r["kind"] == kind]
            rows = [run[k] for k in keys]
            diffs = [int(run[k]["success"]) - int(runs[0][k]["success"]) for k in keys]
            latency = [q["roundtrip_ms"] for r in rows for q in r["queries"]]
            p50, p95 = np.percentile(latency, [50, 95])
            lines.append(
                f"| {path.name} | {kind} | {len(rows)} | {percent(rows, 'success')} | "
                f"{100 * mean(diffs):+.1f} | {diffs.count(1)}/{diffs.count(-1)} | "
                f"{percent(rows, 'touch')} | {percent(rows, 'other_success')} | "
                f"{sum(r['fallback'] for r in rows)} | {mean(r['steps'] for r in rows):.1f} | "
                f"{p50:.1f}/{p95:.1f} |"
            )
    if {"cf", "control"}.issubset(kinds):
        lines.append("")
        for path, run in zip(directories, runs):
            n, both = paired_goal_rate(run)
            lines.append(
                f"- {path.name} paired goals solved {both}/{n} ({2 * n}/{len(run)} episodes paired)"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="First run is the reference")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/instructions.jsonl"))
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    args = parser.parse_args()
    if bool(args.runs) == bool(args.cache):
        parser.error("Specify run directories or --cache")
    if args.cache:
        print(language_metrics(args.data, args.split, args.cache))
    else:
        print(report(args.runs))


if __name__ == "__main__":
    main()
