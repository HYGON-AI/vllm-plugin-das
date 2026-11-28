# SPDX-License-Identifier: Apache-2.0
"""Carry the graph dispatcher's uniform-query guarantee into sparse scoring."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_uniform_queries = ContextVar("hcu_decode_scorer_uniform_queries", default=None)


@contextmanager
def uniform_decode_scorer_scope(desc):
    # FULL mixed/varlen descriptors have no uniform count; capture-time dummy
    # lengths alone cannot establish the grouping contract for future replay.
    count = (getattr(desc, "uniform_token_count", None)
             if getattr(getattr(desc, "cg_mode", None), "name", None) == "FULL"
             else None)
    token = _uniform_queries.set(count)
    try:
        yield
    finally:
        _uniform_queries.reset(token)


def decode_scorer_group_size(rows: int, heads: int) -> int:
    if (os.environ.get("VLLM_HCU_INDEXER_GROUPED_REUSE", "1") == "1"
            and _uniform_queries.get() == 8 and heads == 32
            and rows > 0 and rows % 8 == 0):
        return 4
    return 1
