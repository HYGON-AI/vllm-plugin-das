# SPDX-License-Identifier: Apache-2.0
"""Qwen4 packed top-8 routes, including Graph padding."""
from ..moe.packed_routes import prepare_routes as _prepare_routes


def prepare_routes(x, weights, ids):
    return _prepare_routes(x, weights, ids, experts=256)
