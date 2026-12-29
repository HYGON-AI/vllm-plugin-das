# SPDX-License-Identifier: Apache-2.0
"""Optional faster JSON parsing for large OpenAI completion requests."""
from functools import partial, wraps

import msgspec
from fastapi.routing import APIRoute, request_response

_MIN_BYTES = 8192
_decoder = msgspec.json.Decoder(float_hook=float)


async def _read_json(request, original):
    if hasattr(request, "_json"):
        return await original()
    body = await request.body()
    if len(body) >= _MIN_BYTES:
        try:
            request._json = _decoder.decode(body)
        except (msgspec.DecodeError, RecursionError, UnicodeError):
            # Preserve Starlette's accepted encodings and JSON error locations.
            pass
        else:
            return request._json
    return await original()


def _wrap(handler):
    @wraps(handler)
    async def handle(request):
        if "json" in vars(request):
            return await handler(request)
        # Keep FastAPI's content-type handling, dependencies and validation.
        # Restrict the override to this Request and break the reference cycle.
        request.json = partial(_read_json, request, request.json)
        try:
            return await handler(request)
        finally:
            del request.json

    return handle


def install(app):
    for route in app.routes:
        if (type(route) is APIRoute and route.path == "/v1/completions"
                and route.methods == {"POST"} and not getattr(route, "_hcu_json", False)):
            candidate = request_response(_wrap(route.get_route_handler()))
            # Leave custom ASGI wrappers (including access checks) in place.
            if getattr(route.app, "__code__", None) is not candidate.__code__:
                continue
            route.app = candidate
            route._hcu_json = True
