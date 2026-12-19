"""Optional loopback test with the pinned OpenPI server/client and dummy actions."""

from unittest import TestCase, main

import numpy as np
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from websockets.asyncio.server import serve

from pi_improve.evaluate import connect
from pi_improve.serve import SeededPolicy


class DummyPolicy:
    def set_seed(self, seed):
        self.seed = seed

    def infer(self, obs):
        if "sampling_seed" in obs or obs["observation/image"].shape != (224, 224, 3):
            raise ValueError("Schema mismatch")
        return {
            "actions": np.full((10, 7), self.seed, np.float32),
            "policy_timing": {"infer_ms": 0.0, "action_gap_rms": None},
        }


class TransportTest(TestCase):
    def test_round_trip(self):
        import asyncio

        from openpi.serving.websocket_policy_server import _health_check

        policy = WebsocketPolicyServer(
            SeededPolicy(DummyPolicy()), metadata={"guidance_mode": "base", "seeded_protocol": 1}
        )

        async def check():
            async with serve(
                policy._handler,
                "127.0.0.1",
                0,
                process_request=_health_check,
                max_size=None,
                compression=None,
            ) as server:
                port = server.sockets[0].getsockname()[1]
                await asyncio.wait_for(asyncio.to_thread(client_check, port), timeout=20)

        def client_check(port):
            client, _ = connect(port, "base")
            try:
                packet = {
                    "observation/image": np.zeros((224, 224, 3), np.uint8),
                    "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
                    "observation/state": np.zeros(8),
                    "prompt": "把碗放到盘子上。",
                }
                for seed in (1, 3):
                    result = client.infer({**packet, "sampling_seed": seed})
                    np.testing.assert_array_equal(result["actions"], np.full((10, 7), seed))
            finally:
                client._ws.close()

        asyncio.run(check())


if __name__ == "__main__":
    main()
