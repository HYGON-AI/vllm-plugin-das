# SPDX-License-Identifier: Apache-2.0
"""Optional faster JSON parsing for large OpenAI completion requests."""
from functools import partial, wraps
from inspect import getclosurevars, isfunction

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


def _standard_handler(route):
    # request_response(custom_handler) has the same outer code as a stock
    # route. Check both layers and keep the actual handler and dependencies.
    app = route.app
    if not isfunction(app) or app.__code__.co_freevars != ("f",):
        return None
    standard = APIRoute.get_route_handler(route)
    if app.__code__ is not request_response(standard).__code__:
        return None
    try:
        handler = getclosurevars(app).nonlocals["f"]
        if (isfunction(handler) and handler.__code__ is standard.__code__
                and getclosurevars(handler).nonlocals.get("dependant") is route.dependant):
            return handler
    except ValueError:  # Empty closure cell.
        pass
    return None


def install(app):
    for route in app.routes:
        if (type(route) is APIRoute and route.path == "/v1/completions"
                and route.methods == {"POST"} and not getattr(route, "_hcu_json", False)):
            handler = _standard_handler(route)
            if handler is not None:
                route.app = request_response(_wrap(handler))
                route._hcu_json = True
