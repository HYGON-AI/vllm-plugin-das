# SPDX-License-Identifier: Apache-2.0
"""Bind the reduced H16 scoring width to a real, per-step MRv2 DP vote."""

from functools import wraps

import numpy as np

CAP = 131072


def eligible(state, limits, lookahead):
    # MRv2 stores prompt length plus max_tokens on the CPU. Never fetch GPU
    # sequence lengths or use the first request as a permanent upper bound.
    if type(lookahead) is not int or lookahead != 6:
        return False
    idx = getattr(state, "idx_mapping_np", None)
    if not (
        type(idx) is np.ndarray
        and idx.ndim == 1
        and idx.dtype == np.intp
        and 0 < idx.size <= 8
        and type(limits) is np.ndarray
        and limits.ndim == 1
        and limits.dtype == np.int32
    ):
        return False
    if int(idx.min()) < 0 or int(idx.max()) >= len(limits):
        return False
    lengths = limits[idx]
    return int(lengths.min()) > 0 and int(lengths.max()) + lookahead <= CAP


def guarded(runner, dispatch, full):
    if (
        runner.dp_size != 8
        or runner.dp_rank not in range(8)
        or runner.decode_query_len != 6
        or getattr(runner, "ubatch_runner", None) is not None
    ):
        raise ValueError("Require plain DP8 DFly5 dispatch")
    if "gather_batch_req_state" in vars(runner):
        raise RuntimeError("Request state already wrapped")
    allowed = None
    seen = set()
    gather = runner.gather_batch_req_state

    @wraps(gather)
    def collect(scheduler_output, dummy_run):
        nonlocal allowed
        allowed = None
        state, uniform = gather(scheduler_output, dummy_run)
        allowed = dummy_run is True or eligible(
            state, runner.req_states.max_seq_len, runner.decode_query_len
        )
        return state, uniform

    @wraps(dispatch)
    def agree(*args, **kwargs):
        nonlocal allowed
        permitted = allowed is True
        allowed = None
        if (
            len(args) != 6
            or args[4:6] != (8, runner.dp_rank)
            or kwargs.get("allow_ubatching")
            or kwargs.get("dp_sync_state") is not None
        ):
            raise RuntimeError("Changing EP8 dispatch contract")
        kwargs["need_eager"] = kwargs.get("need_eager", False) or not permitted
        result, sync = dispatch(*args, **kwargs)
        if result.cg_mode == full and not permitted:
            raise RuntimeError("Invalid H16 graph admission")
        info = (permitted, result.cg_mode == full)
        if info not in seen:
            seen.add(info)
            print(
                "EP8_SCORE_VOTE", runner.dp_rank, int(info[0]), int(info[1]), flush=True
            )
        return result, sync

    runner.gather_batch_req_state = collect
    print("EP8_SCORE_GUARD", runner.dp_rank, CAP, flush=True)
    return agree
