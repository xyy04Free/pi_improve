"""Roll out one prompt variant on a reproducible subset of LIBERO."""

import argparse
import hashlib
import random
import subprocess
import time
from itertools import groupby
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .experiment import dump, fingerprint, make_plan, open_run
from .simulator import SETTLE, Counterfactual, init_libero, make_env, policy_input


def connect(port, mode):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=4) as check:
        if check.status != 200:
            raise RuntimeError("Server health check failed")
    client = WebsocketClientPolicy("127.0.0.1", port)
    meta = client.get_server_metadata()
    if meta.get("seeded_protocol") != 1 or meta.get("guidance_mode") != mode:
        raise ValueError(f"Expected pi_improve.serve --mode {mode}, got {meta}")
    return client, meta


def rollout(env, states, job, client, replan, video=None):
    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    env.reset()
    initial = states[job["state"]]
    obs = env.set_init_state(initial)
    cf = None
    if job["suite"] == "libero_cf_object":
        cf = Counterfactual(env, job["task"], job["target"])
    for _ in range(10):
        obs, _, done, _ = env.step(SETTLE)
        if done:
            raise ValueError("Task already complete during initial settling")
    # A fingerprint of the actual starting state detects inconsistent rollouts.
    state_hash = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
    timings, frames = [], []
    start = time.perf_counter()
    for step in range(job["max_steps"]):
        if video:
            frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        if step % replan == 0:
            packet = policy_input(obs, job["prompt"])
            packet["sampling_seed"] = int(
                np.random.SeedSequence([seed, step // replan]).generate_state(1)[0]
            )
            if client is None:
                # Smoke mode exercises observations and the environment only.
                actions = np.tile(SETTLE, (replan, 1))
            else:
                tick = time.perf_counter()
                reply = client.infer(packet)
                elapsed_ms = (time.perf_counter() - tick) * 1000
                timings.append({**reply["policy_timing"], "roundtrip_ms": elapsed_ms})
                actions = np.asarray(reply["actions"])
                if (
                    actions.ndim != 2
                    or actions.shape[1] != 7
                    or len(actions) < replan
                    or not np.isfinite(actions).all()
                ):
                    raise ValueError("Expected a finite [horizon >= replan, 7] action chunk")
        obs, _, done, _ = env.step(actions[step % replan].tolist())
        if cf:
            cf.observe()
        if done:
            break
    wall_s = time.perf_counter() - start
    result = cf.result() if cf else {"success": bool(done)}
    if video:
        import imageio.v2 as imageio

        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        imageio.mimwrite(str(video), frames, fps=20, macro_block_size=1)
    if client is None:
        result = {"success": None}  # never score dummy actions
    return {
        **result,
        "steps": step + 1,
        "queries": timings,
        "wall_s": wall_s,
        "initial_sha256": state_hash,
        "status": "ok",
    }


def revision(directory):
    proc = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return proc.stdout.strip() or "unknown"


def run(args):
    jobs = make_plan(
        args.data,
        args.split,
        args.ids,
        args.trials,
        args.start,
        args.seed,
        args.cache,
        args.limit,
        args.max_steps,
    )
    if args.backend == "plan":
        print(f"{len(jobs)} episodes, at most {sum(j['max_steps'] for j in jobs)} control steps")
        for j in jobs[:5]:
            print(f"{j['name']}  seed={j['seed']}  {j['prompt']}")
        return
    if args.backend == "smoke" and not args.max_steps:
        for j in jobs:
            j["max_steps"] = 2
    root = args.libero_root or Path(
        ".vendor/vla-cf"
        if jobs[0]["suite"] == "libero_cf_object"
        else ".vendor/openpi/third_party/libero"
    )
    if not (root / "libero/libero").is_dir():
        raise FileNotFoundError(f"Missing simulator checkout {root}")
    client, meta = (None, {}) if args.backend == "smoke" else connect(args.port, args.mode)
    out = args.out
    manifest = dict(
        protocol=1,
        backend=args.backend,
        server=meta,
        split=args.split,
        simulator=revision(root),
        code=revision(Path(__file__).resolve().parents[1]),
        data_sha256=fingerprint(args.data),
        cache_sha256=fingerprint(args.cache) if args.cache else None,
        replan=args.replan,
        jobs=jobs,
    )
    pending = open_run(out, manifest)
    print(f"{args.backend}: {len(pending)}/{len(jobs)} remaining", flush=True)
    if not pending:
        return
    bench = init_libero(root, out / "env")
    for (suite, task), group in groupby(pending, key=lambda j: (j["suite"], j["task"])):
        env, states = make_env(bench, suite, task, args.seed)
        try:
            for j in group:
                name = j["name"]
                video = (out / f"{name}.mp4") if args.video else None
                try:
                    result = rollout(env, states, j, client, args.replan, video)
                except Exception as exc:
                    # Keep the failed attempt visible and leave this job eligible for retry.
                    dump(
                        out / f"{name}.error-{time.time_ns()}.json",
                        {"status": "error", "type": type(exc).__name__, "error": str(exc)},
                    )
                    raise
                dump(out / f"{name}.json", result)
                print(f"{name} steps={result['steps']} success={result['success']}", flush=True)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["plan", "smoke", "policy"], default="plan")
    parser.add_argument("--data", type=Path, default=Path("data/instructions.jsonl"))
    parser.add_argument("--cache", type=Path, help="Qwen JSONL. Omit for raw instructions.")
    parser.add_argument("--split", choices=["test", "dev"], default="test")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int, help="Number of instructions, before expanding states")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mode", choices=["base", "fixed", "adaptive"], default="base")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--replan", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--libero-root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.backend != "plan" and not args.out:
        parser.error("choose --out for simulator results")
    run(args)


if __name__ == "__main__":
    main()
