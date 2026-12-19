"""CPU tests for guidance math and the policy adapter. No weights are downloaded."""

import dataclasses
import unittest
from types import SimpleNamespace

import numpy as np

from pi_improve.guidance import Guidance, _Policy, build_policy


class GuidanceTest(unittest.TestCase):
    def test_tf_cag_and_identity(self):
        cond = np.arange(70, dtype=np.float32).reshape(10, 7) / 17
        masked = np.full_like(cond, -0.2)
        fixed, s, d = Guidance("fixed", 2).combine(cond, masked)
        np.testing.assert_allclose(fixed, masked + 2 * (cond - masked))
        self.assertEqual(s, 2)
        self.assertGreater(d, 0)
        for mode in ("fixed", "adaptive"):
            np.testing.assert_array_equal(Guidance(mode, 1).combine(cond, masked)[0], cond)
            np.testing.assert_array_equal(Guidance(mode).combine(cond, cond)[0], cond)

    def test_adaptive_limits_extrapolation_and_ignores_padding(self):
        rule = Guidance("adaptive", scale=2, tau=0.25)
        masked = np.zeros((10, 32), np.float32)
        previous_scale = 2.0
        for value in (0.0, 0.25, 1.0, 10.0):
            cond = np.full_like(masked, value)
            cond[:, 7:] = 300
            result, scale, gap = rule.combine(cond, masked)
            self.assertEqual(gap, value)
            self.assertAlmostEqual(scale, 1 + 0.25 / (0.25 + value))
            self.assertLessEqual(scale, previous_scale)
            self.assertLess(np.abs(result[:, :7] - value).max(), 0.25)
            previous_scale = scale

    def test_reject_invalid_input(self):
        for mode, scale, tau in (
            ("bad", 2, 1),
            ("fixed", 0, 1),
            ("base", np.inf, 1),
            ("adaptive", 2, np.nan),
            ("adaptive", 2, 0),
        ):
            with self.assertRaises(ValueError):
                build_policy(mode, scale, 0, "", tau=tau)
        cond = np.zeros((10, 32))
        for masked in (None, np.zeros((1, 32)), np.full_like(cond, np.nan)):
            with self.assertRaises(ValueError):
                Guidance("fixed").combine(cond, masked)
        with self.assertRaises(ValueError):
            Guidance("base").combine(np.zeros((10, 6)))


@dataclasses.dataclass(frozen=True)
class _Observation:
    state: object
    tokenized_prompt: object
    tokenized_prompt_mask: object

    @classmethod
    def from_dict(cls, batch):
        return cls(**batch)

    replace = dataclasses.replace


class _Backend:
    """Records the normalized tensors at the OpenPI policy boundary."""

    metadata = {"test_backend": True}
    _is_pytorch_model = False
    _model = SimpleNamespace(action_horizon=10, action_dim=32)
    _sample_kwargs = {"num_steps": 10}

    def __init__(self):
        self.calls = []

    def _input_transform(self, obs):
        self.inputs = obs
        return {
            "state": obs["observation/state"],
            "tokenized_prompt": np.array([42, 0]),
            "tokenized_prompt_mask": np.array([True, False]),
        }

    def _sample_actions(self, key, observation, *, noise, num_steps):
        self.calls.append((observation, noise, num_steps))
        return noise + observation.tokenized_prompt_mask.sum()

    def _output_transform(self, outputs):
        # Nonlinearity deliberately tests that branches combine before decoding.
        return {"actions": outputs["actions"][:, :7] ** 2}


def _array_backend():
    try:
        import jax
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise
        # Keep CPU-only development possible without JAX or OpenPI installed.
        return SimpleNamespace(
            numpy=np,
            tree=SimpleNamespace(map=lambda fn, data: {k: fn(v) for k, v in data.items()}),
            random=SimpleNamespace(
                key=int,
                split=lambda key, n: tuple(range(key + 1, key + 1 + n)),
                normal=lambda key, shape: np.random.default_rng(key).standard_normal(
                    shape, dtype=np.float32
                ),
            ),
        )
    return jax


class PolicyTest(unittest.TestCase):
    def test_mask_shared_noise_transform_order_and_replay(self):
        request = {
            "observation/state": np.ones(8, np.float32),
            "observation/image": np.zeros((4, 4, 3), np.uint8),
            "observation/wrist_image": np.zeros((4, 4, 3), np.uint8),
            "prompt": "put the bowl on the plate",
            "task_id": "must never reach the backend",
        }
        backend = _Backend()
        arrays = _array_backend()
        policy = _Policy(backend, Guidance("fixed"), 19, "test", arrays, _Observation)
        first = policy.infer(request)
        self.assertNotIn("task_id", backend.inputs)
        self.assertEqual(len(backend.calls), 2)
        (cond, noise, steps), (masked, repeated, _) = backend.calls
        self.assertEqual(steps, 10)
        self.assertIs(noise, repeated)
        self.assertEqual(noise.shape, (1, 10, 32))
        np.testing.assert_array_equal(cond.tokenized_prompt, [[42, 0]])
        np.testing.assert_array_equal(masked.tokenized_prompt, [[0, 0]])
        np.testing.assert_array_equal(masked.tokenized_prompt_mask, [[False, False]])
        np.testing.assert_array_equal(cond.state, masked.state)
        np.testing.assert_allclose(first["actions"], (np.asarray(noise)[0, :, :7] + 2) ** 2, atol=1e-5)
        self.assertAlmostEqual(first["policy_timing"]["action_gap_rms"], 1)
        self.assertFalse(np.array_equal(policy.infer(request)["actions"], first["actions"]))
        policy.set_seed(19)
        np.testing.assert_array_equal(first["actions"], policy.infer(request)["actions"])

        single = _Backend()
        base = _Policy(single, Guidance("base"), 19, "test", arrays, _Observation)
        self.assertIsNone(base.infer(request)["policy_timing"]["action_gap_rms"])
        self.assertEqual(len(single.calls), 1)
        np.testing.assert_array_equal(single.calls[0][1], noise)
