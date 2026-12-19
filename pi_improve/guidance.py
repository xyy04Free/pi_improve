"""Single-checkpoint action guidance for the JAX OpenPI pi05_libero policy."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Guidance:
    """Coefficients operate on normalized chunks, before OpenPI output transforms."""

    mode: str
    scale: float = 2.0
    tau: float = 0.25

    def __post_init__(self):
        if self.mode not in ("base", "fixed", "adaptive"):
            raise ValueError("mode must be base, fixed or adaptive")
        if not math.isfinite(self.scale) or self.scale < 1:
            raise ValueError("scale must be finite and >= 1")
        if not math.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and > 0")

    def combine(self, conditional, masked=None):
        """Return (normalized actions, effective scale, active-channel RMS gap)."""
        cond = np.asarray(conditional, dtype=np.float32)
        if cond.ndim != 2 or cond.shape[0] == 0 or cond.shape[1] < 7:
            raise ValueError("expected a nonempty [horizon, >=7] LIBERO action chunk")
        if not np.isfinite(cond).all():
            raise ValueError("nonfinite conditional actions")
        if self.mode == "base":
            return cond, 1.0, None

        uncond = np.asarray(masked, dtype=np.float32)
        if uncond.shape != cond.shape or not np.isfinite(uncond).all():
            raise ValueError("masked actions must be finite and match the conditional chunk")
        delta = cond - uncond
        # Only these channels reach LIBERO. OpenPI pads the rest to its model dimension.
        gap = float(np.sqrt(np.mean(delta[:, :7].astype(np.float64) ** 2)))
        scale = self.scale
        if self.mode == "adaptive":
            scale = 1 + (self.scale - 1) * self.tau / (self.tau + gap)
        # Match TF-CAG for fixed scale. Keep the scale=1 control bit-identical.
        guided = cond if scale == 1 else uncond + scale * delta
        return guided, float(scale), gap


class _Policy:
    """Thin adapter for the pinned OpenPI backend, serving one episode at a time."""

    def __init__(self, base, guidance, seed, checkpoint, jax, observation_cls):
        if base._is_pytorch_model:
            raise ValueError("Use the original JAX pi05_libero checkpoint with params/ and assets/")
        self._base = base
        self._guidance = guidance
        self._jax = jax
        self._observation_cls = observation_cls
        self.metadata = {
            **base.metadata,
            "checkpoint": str(checkpoint),
            "guidance_mode": guidance.mode,
            "guidance_scale": 1.0 if guidance.mode == "base" else guidance.scale,
            "guidance_tau": guidance.tau,
        }
        self.set_seed(seed)

    def set_seed(self, seed: int) -> None:
        """Reset the noise stream at the start of a paired episode."""
        self._key = self._jax.random.key(seed)

    def infer(self, obs: dict) -> dict:
        start = time.perf_counter()
        base, jax = self._base, self._jax
        # Never pass task labels, success flags or a reference prompt to the model.
        keys = ("observation/image", "observation/wrist_image", "observation/state", "prompt")
        inputs = base._input_transform({key: obs[key] for key in keys})
        batch = jax.tree.map(lambda x: jax.numpy.asarray(x)[None, ...], inputs)
        observation = self._observation_cls.from_dict(batch)

        # Match VLA-CF's 4-way split in ALL modes. Same noise within a query and
        # across paired methods for the same seed and replan index.
        self._key, noise_key, cond_key, masked_key = jax.random.split(self._key, 4)
        model = base._model
        noise = jax.random.normal(noise_key, (1, model.action_horizon, model.action_dim))

        def sample(key, observation):
            values = base._sample_actions(key, observation, noise=noise, **base._sample_kwargs)
            # Synchronize before dispatching the next branch, keeping batch size one.
            return np.asarray(values[0])

        cond = sample(cond_key, observation)
        masked = None
        if self._guidance.mode != "base":
            # pi05_libero uses discrete_state_input=False. All prompt tokens can
            # be hidden here without also removing discretized robot state.
            no_text = observation.replace(
                tokenized_prompt=jax.numpy.zeros_like(observation.tokenized_prompt),
                tokenized_prompt_mask=jax.numpy.zeros_like(observation.tokenized_prompt_mask),
            )
            masked = sample(masked_key, no_text)

        actions, scale, gap = self._guidance.combine(cond, masked)
        output = base._output_transform({"state": np.asarray(batch["state"][0]), "actions": actions})
        final = output["actions"]
        if final.shape != (model.action_horizon, 7) or not np.isfinite(final).all():
            raise ValueError("invalid LIBERO actions after OpenPI output transforms")
        output["policy_timing"] = {
            "infer_ms": (time.perf_counter() - start) * 1000,
            "guidance_scale": scale,
            "action_gap_rms": gap,
        }
        return output


def build_policy(mode: str, scale: float, seed: int, checkpoint: str, *, tau: float = 0.25):
    """Load one OpenPI model. Import GPU dependencies only on the policy server."""
    guidance = Guidance(mode, scale, tau)
    import jax
    from openpi.models.model import Observation
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    config = get_config("pi05_libero")
    if config.model.discrete_state_input:
        raise ValueError("masked prompt would also remove robot state, check OpenPI config")
    base = create_trained_policy(config, checkpoint)
    return _Policy(base, guidance, seed, checkpoint, jax, Observation)
