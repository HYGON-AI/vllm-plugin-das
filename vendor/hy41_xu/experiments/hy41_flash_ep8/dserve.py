# SPDX-License-Identifier: Apache-2.0
"""DP8 server entry point. Preserve normal load balancing except on exact full-prompt cache reuse."""

if __name__ == "__main__":
    import sys
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from local_route import LocalRoute
    from vllm.entrypoints.cli.main import main

    init = DPLBAsyncMPClient.__init__

    def with_affinity(client, *args, **kwargs):
        init(client, *args, **kwargs)
        if len(client.core_engines) == 8 and client.client_count == 1:
            client.get_core_engine_for_request = LocalRoute(client)
            print("DP8 full-prompt cache affinity active", flush=True)

    DPLBAsyncMPClient.__init__ = with_affinity
    sys.exit(main())
