import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pi_improve.counterfactual import paired_targets
from pi_improve.evaluate import rollout
from pi_improve.experiment import dump, make_plan, open_run
from pi_improve.report import language_metrics, paired_goal_rate, report
from pi_improve.serve import SeededPolicy
from pi_improve.simulator import Counterfactual, policy_input

DATA = Path(__file__).resolve().parents[1] / "data/instructions.jsonl"


def plan(**kwargs):
    return make_plan(DATA, "test", None, 1, 0, 7, **kwargs)


class PlanTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_cache_integrity_fallback_and_split(self):
        jobs = plan()
        self.assertEqual(len(jobs), 27)
        cached = self.root / "prompts.jsonl"
        items = [
            dict(
                id=j["id"],
                instruction=j["instruction"],
                mode="structured",
                model="test",
                prompt=j["instruction"],
                ok=False,
                slots=None,
                latency_ms=5.0,
            )
            for j in jobs
        ]

        def save(rows):
            cached.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

        save(items)
        self.assertTrue(all(j["fallback"] for j in plan(cache=cached)))
        scores = language_metrics(DATA, "test", cached)
        self.assertEqual(scores["exact_slots"], 0.0)
        self.assertEqual(scores["fallback"], 27)
        for bad in (items[:-1], items + items[:1], [dict(items[0], instruction="wrong"), *items[1:]]):
            save(bad)
            with self.assertRaises(ValueError):
                plan(cache=cached)
        with self.assertRaises(ValueError):
            make_plan(DATA, "test", None, 2, 49, 7)

    def test_resume_pairing_and_missing_results(self):
        a, b = self.root / "a", self.root / "b"
        jobs = plan(limit=1)
        manifest = dict(
            jobs=jobs,
            backend="policy",
            protocol=1,
            split="test",
            simulator="a",
            code="b",
            data_sha256="c",
            replan=5,
        )
        self.assertEqual(open_run(a, manifest), jobs)
        open_run(b, manifest)
        data = dict(
            status="ok", steps=8, success=False, initial_sha256="same", queries=[dict(roundtrip_ms=5)]
        )
        filename = jobs[0]["name"] + ".json"
        dump(a / filename, data)
        self.assertFalse(open_run(a, manifest))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report([a, b])
        with self.assertRaisesRegex(ValueError, "Experiment changed"):
            open_run(a, dict(manifest, replan=3))
        dump(b / filename, dict(data, initial_sha256="changed"))
        with self.assertRaisesRegex(ValueError, "initial state"):
            report([a, b])
        dump(b / filename, dict(data, success=True))
        self.assertIn("+100.0 | 1/0", report([a, b]))
        dump(a / "manifest.json", dict(manifest, backend="smoke"))
        with self.assertRaisesRegex(ValueError, "Smoke"):
            report([a])

    def test_counterfactual_goal_switch(self):
        rows = list(
            paired_targets(
                {
                    "libero_cf_object/05-pick_up_the_milk_and_place_it_in_the_basket.bddl": [
                        "in milk_1 basket_1_contain_region",
                        "in ketchup_1 basket_1_contain_region",
                    ]
                }
            )
        )
        self.assertEqual(rows[0]["task"], rows[1]["task"])
        self.assertIn("ketchup", rows[1]["instruction"])
        cf = Counterfactual.__new__(Counterfactual)
        cf.env = SimpleNamespace(evaluate_conditions=lambda _: {"a": False, "b": True})
        cf.conditions, cf.touches = ["a", "b"], [False, True]
        cf.target = 0
        self.assertFalse(cf.result()["success"])
        self.assertTrue(cf.result()["other_success"])
        cf.target = 1
        self.assertTrue(cf.result()["success"] and cf.result()["touch"])

    def test_goal_pair_requires_two_exclusive_successes_from_one_state(self):
        sample = dict(
            task="same",
            target=0,
            seed=7,
            state=0,
            success=True,
            other_success=False,
            initial_sha256="identical",
        )
        run = {"cf": sample, "control": dict(sample, target=1)}
        self.assertEqual(paired_goal_rate(run), (1, 1))
        run["control"]["other_success"] = True
        self.assertEqual(paired_goal_rate(run), (1, 0))
        run["control"]["initial_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "different states"):
            paired_goal_rate(run)


class RolloutTests(unittest.TestCase):
    def test_no_privileged_observations(self):
        image = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
        tools = SimpleNamespace(convert_to_uint8=lambda x: x, resize_with_pad=lambda x, h, w: x)
        obs = dict(
            robot0_eef_pos=[0, 0, 1],
            robot0_eef_quat=[0, 0, 0, 1],
            robot0_gripper_qpos=[1, 1],
            agentview_image=image,
            robot0_eye_in_hand_image=image,
            privileged="secret",
        )
        with patch.dict("sys.modules", {"openpi_client": SimpleNamespace(image_tools=tools)}):
            packet = policy_input(obs, "move")
        self.assertEqual(
            set(packet), {"prompt", "observation/image", "observation/wrist_image", "observation/state"}
        )
        np.testing.assert_array_equal(packet["observation/image"][0, 0], image[-1, -1])
        self.assertEqual(packet["observation/state"].shape, (8,))

    def test_noise_pairing_and_control_budget(self):
        class Env:
            def seed(self, seed):
                self.value = seed

            def reset(self):
                self.steps = 0

            def set_init_state(self, state):
                self.state = state

            def get_sim_state(self):
                return self.state

            def step(self, action):
                self.steps += 1
                return {}, 0, self.steps == 16, {}

        seeds = []

        def infer(obs):
            self.assertEqual(set(obs), {"prompt"})
            return dict(actions=np.zeros((10, 7)), policy_timing={"infer_ms": 5})

        policy = SeededPolicy(SimpleNamespace(set_seed=seeds.append, infer=infer))
        with patch("pi_improve.evaluate.policy_input", side_effect=lambda obs, text: {"prompt": text}):
            for j in plan(limit=2):
                result = rollout(Env(), np.zeros((1, 2)), j, policy, 5)
                self.assertTrue(result["success"])
                self.assertEqual(result["steps"], 6)
                self.assertEqual(len(result["queries"]), 2)
        self.assertEqual(seeds[:2], seeds[2:])
        self.assertNotEqual(seeds[0], seeds[1])
