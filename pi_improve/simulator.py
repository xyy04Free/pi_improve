"""LIBERO adapters. Import the simulator only in the client process."""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

BUDGETS = {"libero_spatial": 220, "libero_goal": 300, "libero_object": 280, "libero_cf_object": 280}
SETTLE = [0.0] * 6 + [-1.0]


def init_libero(repo, work):
    """Select exactly one fork, with its own config. Never change ~/.libero."""
    root = Path(repo).resolve() / "libero" / "libero"
    if not (root / "benchmark" / "__init__.py").is_file():
        raise FileNotFoundError(f"Expected a LIBERO checkout at {repo}")
    if "libero.libero" in sys.modules:
        raise RuntimeError("Use a fresh process when switching LIBERO checkouts")
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    config = Path(tempfile.mkdtemp(dir=work))
    paths = {
        key: str(root / subdir)
        for key, subdir in [
            ("benchmark_root", "."),
            ("bddl_files", "bddl_files"),
            ("init_states", "init_files"),
            ("assets", "assets"),
        ]
    }
    paths["datasets"] = str(work)
    if (root / "conditions").is_dir():
        paths["conditions"] = str(root / "conditions")
    (config / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    sys.path.insert(0, str(root.parents[1]))
    from libero.libero import benchmark

    if Path(benchmark.__file__).resolve().parents[1] != root:
        raise ImportError("Wrong LIBERO fork resolved")
    return benchmark


def load_states(path):
    """Load the pinned NumPy arrays without enabling unrestricted pickle."""
    import torch

    allowed = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(allowed):
        states = torch.load(path, map_location="cpu", weights_only=True)
    states = np.asarray(states)
    if states.ndim != 2 or not np.isfinite(states).all():
        raise ValueError(f"Invalid initial states: {path}")
    return states


def make_env(benchmark, suite, task, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    registry = benchmark.get_benchmark_dict()
    if suite not in registry:
        raise ValueError(f"{suite} unavailable, check --libero-root")
    bench = registry[suite]()
    idx = bench.get_task_names().index(task)
    spec = bench.get_task(idx)
    states = load_states(Path(get_libero_path("init_states")) / suite / spec.init_states_file)
    np.random.seed(seed)
    env = OffScreenRenderEnv(
        bddl_file_name=bench.get_task_bddl_file_path(idx), camera_heights=256, camera_widths=256
    )
    env.seed(seed)
    return env, states


def policy_input(obs, prompt):
    from openpi_client import image_tools

    def camera(key):
        rgb = np.ascontiguousarray(obs[key][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(rgb, 224, 224))

    quat = np.asarray(obs["robot0_eef_quat"])
    w = np.clip(quat[3], -1, 1)
    den = np.sqrt(1 - w * w)
    rot = np.zeros(3) if den == 0 else quat[:3] * (2 * np.arccos(w) / den)
    state = np.concatenate((obs["robot0_eef_pos"], rot, obs["robot0_gripper_qpos"]))
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Invalid LIBERO proprioception")
    return {
        "observation/image": camera("agentview_image"),
        "observation/wrist_image": camera("robot0_eye_in_hand_image"),
        "observation/state": state,
        "prompt": prompt,
    }


class Counterfactual:
    """Evaluator-only predicates for the two goals of LIBERO-CF-Object."""

    def __init__(self, env, task, target):
        from libero.libero import get_libero_path

        db = Path(get_libero_path("conditions")) / "libero_cf_object.json"
        self.conditions = json.loads(db.read_text(encoding="utf-8"))[f"libero_cf_object/{task}.bddl"]
        if len(self.conditions) != 2 or target not in (0, 1):
            raise ValueError("Expected two CF-Object conditions")
        self.target = target
        self.env = env
        env.set_success_any_conditions(self.conditions)
        self.touches = [False, False]
        self.objects = [env.env.objects_dict[c.split()[1]] for c in self.conditions]
        self.gripper = env.robots[0].gripper

    def observe(self):
        for i, obj in enumerate(self.objects):
            if not self.touches[i]:
                self.touches[i] = bool(self.env.env.check_contact(self.gripper, obj))

    def result(self):
        results = self.env.evaluate_conditions(self.conditions)
        i = self.target
        return {
            "success": bool(results[self.conditions[i]]),
            "touch": self.touches[i],
            "other_success": bool(results[self.conditions[1 - i]]),
            "other_touch": self.touches[1 - i],
        }
