"""Use the frozen upstream request coordinator, adding client discovery and health."""

import asyncio
import hashlib
import importlib.util
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'upstream_pd_5f1df80d/mooncake_connector_proxy.py'
SHA256 = 'ed6d75b20026fd8714748e6bd3803b1ddaf3857f76ab6f397dbce52582d2e16f'


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA256
    spec = importlib.util.spec_from_file_location('frozen_mooncake_proxy', SOURCE)
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)
    upstream.global_args = upstream.parse_args()
    app = upstream.app

    if os.environ.get('HY4_PD_PROXY_DISABLE_KEEPALIVE') == '1':
        # Keep this instance's transport policy separate from the frozen
        # coordinator. Fresh connections avoid reusing a server-closed socket.
        httpx = upstream.httpx
        class FreshConnections:
            Limits = httpx.Limits
            @staticmethod
            def AsyncClient(**kwargs):
                kwargs['limits'] = httpx.Limits(max_connections=None,
                                               max_keepalive_connections=0)
                kwargs['trust_env'] = False
                return httpx.AsyncClient(**kwargs)
        upstream.httpx = FreshConnections

    prefill_states = {}
    transport_failures = 0
    if os.environ.get('HY4_PD_PROXY_GUARD_PREFILL') == '1':
        original_send = upstream.send_request_to_service
        original_stream = upstream.stream_service_response

        def state(request_id):
            if request_id not in prefill_states:
                prefill_states[request_id] = asyncio.get_running_loop().create_future()
            return prefill_states[request_id]

        async def guarded_send(client, rank, endpoint, body, request_id):
            nonlocal transport_failures
            future = state(request_id)
            try:
                await original_send(client, rank, endpoint, body, request_id)
            except Exception as exc:
                transport_failures += 1
                print(f'PREFILL_TRANSPORT_ERROR request_id={request_id} error={exc!r}', flush=True)
                if not future.done(): future.set_result(exc)
            else:
                if not future.done(): future.set_result(None)

        async def guarded_stream(prefill, rank, decode, endpoint, body, request_id):
            future = state(request_id)
            stream = original_stream(prefill, rank, decode, endpoint, body, request_id)
            pending = None
            decoded = False
            try:
                while True:
                    pending = asyncio.create_task(anext(stream))
                    if not decoded and not future.done():
                        await asyncio.wait([pending, future], return_when=asyncio.FIRST_COMPLETED)
                    if (not decoded and future.done() and future.result() is not None
                            and not pending.done()):
                        # Do not leave D waiting for an unsubmitted P request.
                        raise RuntimeError(f'Prefill HTTP request failed: {future.result()!r}')
                    try: chunk = await pending
                    except StopAsyncIteration: break
                    decoded = True
                    yield chunk
            finally:
                if pending is not None and not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                await stream.aclose()
                prefill_states.pop(request_id, None)

        upstream.send_request_to_service = guarded_send
        upstream.stream_service_response = guarded_stream

    @app.get('/health')
    async def health():
        if not app.state.ready.is_set():
            raise upstream.HTTPException(status_code=503, detail='Prefill bootstrap is not ready')
        for endpoint in app.state.prefill_clients + app.state.decode_clients:
            response = await endpoint['client'].get('/health', timeout=10)
            response.raise_for_status()
        return {'status': 'ready'}

    @app.get('/v1/models')
    async def models():
        response = await app.state.decode_clients[0]['client'].get('/v1/models', timeout=10)
        response.raise_for_status()
        return response.json()

    # The fixed-length client uses the serving tokenizer to check its
    # prompt size. Use D's tokenizer, as in the 1215 fixed HY4 comparison.
    from fastapi import Request, Response

    @app.post('/tokenize')
    @app.post('/detokenize')
    async def tokenization(request: Request):
        if not app.state.ready.is_set():
            raise upstream.HTTPException(status_code=503, detail='PD proxy is not ready')
        response = await app.state.decode_clients[0]['client'].post(
            request.url.path, content=await request.body(),
            headers={'content-type': 'application/json'}, timeout=90)
        return Response(content=response.content, status_code=response.status_code,
                        headers={'content-type': response.headers.get('content-type', 'application/json')})

    @app.get('/metrics')
    async def metrics():
        # vLLM bench computes speculative statistics from counter deltas at
        # the endpoint it benchmarks. Preserve all D replicas in those sums.
        if not app.state.ready.is_set():
            raise upstream.HTTPException(status_code=503, detail='PD proxy is not ready')
        replies = await asyncio.gather(*(
            endpoint['client'].get('/metrics', timeout=10)
            for endpoint in app.state.decode_clients))
        samples = []
        for replica, response in enumerate(replies):
            response.raise_for_status()
            for line in response.text.splitlines():
                if not line.startswith('vllm:spec_decode'):
                    continue
                metric, value = line.rsplit(None, 1)
                if not metric.split('{', 1)[0].endswith('_total'):
                    continue
                label = f'pd_decode_replica="{replica}"'
                metric = (metric[:-1] + ',' + label + '}' if '{' in metric
                          else metric + '{' + label + '}')
                samples.append(metric + ' ' + value)
        samples.append(f'hy4_pd_proxy_prefill_transport_failures_total {transport_failures}')
        return Response('\n'.join(samples) + '\n', media_type='text/plain; version=0.0.4')

    import uvicorn
    uvicorn.run(app, host=upstream.global_args.host, port=upstream.global_args.port)


if __name__ == '__main__':
    main()
