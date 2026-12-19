"""Local WebSocket server for a single seeded, sequential OpenPI client."""

import argparse
import os

import numpy as np

from .guidance import build_policy


class SeededPolicy:
    def __init__(self, policy):
        self.policy = policy

    def infer(self, obs):
        # Per-query keys survive reconnects and interleaving of multiple clients.
        request = dict(obs)
        self.policy.set_seed(int(request.pop("sampling_seed")))
        return self.policy.infer(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "fixed", "adaptive"], default="base")
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--tau", type=float, default=0.25)
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    if jax.default_backend() != "gpu":
        raise RuntimeError("Expected JAX GPU backend. Run the simulator smoke check on CPU instead.")
    policy = build_policy(args.mode, args.scale, 0, args.checkpoint, tau=args.tau)
    # Compile before accepting requests. Each real query resets its own seed.
    warmup = policy.infer(
        {
            "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/state": np.zeros(8, dtype=np.float32),
            "prompt": "pick up the cup",
        }
    )
    print("Warmup", warmup["policy_timing"], flush=True)
    metadata = {**policy.metadata, "seeded_protocol": 1, "device": jax.devices()[0].device_kind}
    print(f"pi05_libero {args.mode} on 127.0.0.1:{args.port}", flush=True)
    WebsocketPolicyServer(
        SeededPolicy(policy), host="127.0.0.1", port=args.port, metadata=metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
