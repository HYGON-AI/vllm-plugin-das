# SPDX-License-Identifier: Apache-2.0
"""Launch the vLLM 0.33 Mooncake router with the optional P-first stream."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import uuid

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
import uvicorn

from hcu_vllm_das.mooncake_first_token_proxy import eligible, stream_first_token


def install(proxy):
    original = proxy._handle_completions

    async def handle(endpoint, request):
        if endpoint != "/v1/completions":
            return await original(endpoint, request)
        body = await request.json()
        if not eligible(endpoint, body):
            return await original(endpoint, request)
        if not proxy.app.state.ready.is_set():
            raise HTTPException(status_code=503, detail="Service Unavailable")

        prefill, dp_rank = proxy.get_next_client(request.app, "prefill")
        decode = proxy.get_next_client(request.app, "decode")
        return StreamingResponse(
            stream_first_token(prefill, dp_rank, decode, endpoint, body, str(uuid.uuid4())),
            media_type="text/event-stream",
        )

    proxy._handle_completions = handle


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, add_help=False,
    )
    parser.add_argument("--base-proxy", required=True, type=Path)
    args, rest = parser.parse_known_args()
    source = args.base_proxy.resolve()
    if not source.is_file() or source == Path(__file__).resolve():
        parser.error("--base-proxy must point to the existing Mooncake proxy script")
    spec = spec_from_file_location("_dsv41_base_mooncake_proxy", source)
    proxy = module_from_spec(spec)
    spec.loader.exec_module(proxy)
    sys.argv = [str(source), *rest]
    proxy.global_args = proxy.parse_args()
    install(proxy)
    uvicorn.run(proxy.app, host=proxy.global_args.host, port=proxy.global_args.port)


if __name__ == "__main__":
    main()
