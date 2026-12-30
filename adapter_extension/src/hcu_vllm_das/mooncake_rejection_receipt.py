# SPDX-License-Identifier: Apache-2.0
"""Report a native vLLM KV rejection notification to the requesting PD Router."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from .mooncake_first_token import KV_CLEANUP_HEADER, PRODUCER_ENGINE_HEADER


@dataclass
class _Receipt:
    transfer_id: str
    submitted: bool = False


_receipt = ContextVar("mooncake_rejection_receipt", default=None)


class ProducerIdentityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if expected := headers.get(PRODUCER_ENGINE_HEADER):
            config = scope["app"].state.vllm_config
            transfer = config.kv_transfer_config
            actual = transfer.engine_id if transfer and transfer.is_kv_producer else None
            rank = headers.get("x-data-parallel-rank", "0")
            # EngineCoreProc.run_engine_core suffixes IDs for data-parallel ranks.
            if actual and (config.parallel_config.data_parallel_size > 1 or rank != "0"):
                actual = f"{actual}_dp{rank}"
            if actual != expected:
                response = JSONResponse(
                    {"error": {"message": "Selected Mooncake Prefill instance has changed.", "code": 409}},
                    status_code=409, headers={PRODUCER_ENGINE_HEADER: "mismatch", "retry-after": "2"},
                )
                return await response(scope, receive, send)
        return await self.app(scope, receive, send)


class RejectionReceiptMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not (transfer_id := Headers(scope=scope).get(KV_CLEANUP_HEADER)):
            return await self.app(scope, receive, send)

        receipt = _Receipt(transfer_id)
        token = _receipt.set(receipt)

        async def send_with_receipt(message):
            if message["type"] == "http.response.start" and message["status"] >= 400 and receipt.submitted:
                MutableHeaders(scope=message)[KV_CLEANUP_HEADER] = receipt.transfer_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_receipt)
        finally:
            _receipt.reset(token)


def install(launcher, engine, *, attach_routes=None):
    original_init = launcher.init_entrypoints_middleware
    original_notify = engine.notify_kv_transfer_request_rejected

    @wraps(original_init)
    def init_middleware(args, app, supported_tasks):
        if "generate" in supported_tasks:
            # The native auth middleware installed below must run first.
            app.add_middleware(ProducerIdentityMiddleware)
        original_init(args, app, supported_tasks)
        if "generate" in supported_tasks:
            config = getattr(args, "additional_config", None)
            if isinstance(config, dict) and config.get("hcu_prefill_fast_json") is True:
                from . import prefill_json
                prefill_json.install(app)
            if attach_routes is not None:
                attach_routes(app)
            # Observe the final HTTP response, including an outer ServerErrorMiddleware 500.
            build_stack = app.build_middleware_stack
            app.build_middleware_stack = lambda: RejectionReceiptMiddleware(build_stack())

    @wraps(original_notify)
    async def notify(self, request_id, kv_transfer_params, **kwargs):
        result = await original_notify(self, request_id, kv_transfer_params, **kwargs)
        receipt = _receipt.get()
        if (receipt is not None and kv_transfer_params.get("do_remote_prefill")
                and kv_transfer_params.get("transfer_id") == receipt.transfer_id):
            receipt.submitted = True
        return result

    launcher.init_entrypoints_middleware = init_middleware
    engine.notify_kv_transfer_request_rejected = notify
    return (
        (launcher, "init_entrypoints_middleware", init_middleware),
        (engine, "notify_kv_transfer_request_rejected", notify),
    )
