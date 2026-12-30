# SPDX-License-Identifier: Apache-2.0
"""Route warmed replay inputs back to the same DP engine in this D-only process."""

import hashlib
import os
import sys
from pathlib import Path

from local_route import LocalRoute


def install(dp, seqs):
    import vllm.v1.engine.core_client as core

    if hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest() != (
        "a94b13d205356e052d4447a1ba8dccd87f5925da0aad9d288c05ee4145eb418a"
    ):
        raise RuntimeError("Recheck DP routing against this version of vLLM")
    cls = core.DPLBAsyncMPClient
    native = cls.__init__

    def init(client, *args, **kwargs):
        native(client, *args, **kwargs)
        if len(client.core_engines) != dp or client.client_count != 1:
            raise RuntimeError("Expected one local API and all DP engines")
        stripe = os.environ.get("HY4_REPLAY_STRIPE_NEW", "0") == "1"
        extra = int(os.environ.get("HY4_REPLAY_AFFINITY_WAIT_SLOTS", "0"))
        affinity = LocalRoute(
            client, max_active=seqs, stripe_new=stripe, warm_queue=extra
        )
        if extra:
            calls = 0

            def report(req):
                nonlocal calls
                engine = affinity(req)
                calls += 1
                if calls % 100 == 0:
                    print("HY4 replay decisions", calls, affinity.counters, flush=True)
                return engine

            client.get_core_engine_for_request = report
            print(f"HY4 bounded replay queue {extra}", flush=True)
        else:
            client.get_core_engine_for_request = affinity
        print(f"HY4 replay stripe new prompts={stripe}", flush=True)
        print(f"HY4 local full-prompt affinity enabled DP{dp}", flush=True)

    cls.__init__ = init


if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    # isort: split
    # Initialize the Core entry points before importing the extension.
    from hcu_vllm_das.models.hy_v4_flash import model

    if (
        not Path(model.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["PYTHONPATH"]))
    ):
        raise RuntimeError(model.__file__)
    print("HY4 source", model.__file__, "PID", os.getpid(), flush=True)
    dp = int(sys.argv[sys.argv.index("--data-parallel-size") + 1])
    if dp > 1:
        install(dp, int(sys.argv[sys.argv.index("--max-num-seqs") + 1]))
    sys.exit(main())
