# SPDX-License-Identifier: Apache-2.0
"""Use one CPU array for all 56 DP vote entries, retaining the real SUM."""

import hashlib
from pathlib import Path

CORE_HASH = "54d65c94d265037a939b3f97ee868e56e9cfaa3390d062f2a8ab53703366c91e"


def validate(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORE_HASH:
        raise RuntimeError("Unexpected vLLM DP voting protocol")
    return raw


def build(sync, utils, group):
    """Bind per runner, after group redirection. No global method changes."""
    import numpy as np
    import torch

    validate(Path(utils.__file__))
    cgm = utils.CUDAGraphMode
    desc = utils.BatchExecutionDescriptor
    state = utils.DPSyncState
    bypass = utils.should_skip_dp_coordination
    seen = False

    def vote(
        cudagraph_manager,
        desired_batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=None,
        num_active_loras=0,
        parallel_config=None,
        allow_ubatching=False,
        uniform_decode=False,
        allow_skip_drafts=False,
    ):
        nonlocal seen
        if dp_size != 8 or allow_ubatching or bypass():
            return sync(
                cudagraph_manager,
                desired_batch_desc,
                num_tokens,
                num_reqs,
                uniform_token_count,
                dp_size,
                dp_rank,
                max_query_len,
                num_active_loras,
                parallel_config,
                allow_ubatching,
                uniform_decode,
                allow_skip_drafts,
            )
        if dp_rank != group.rank_in_group or group.world_size != 8:
            raise RuntimeError("DP8 voting group changed")
        # The previous step can still own a view of row zero. Never recycle this slab.
        slab = np.zeros((7, 8), dtype=np.int32)
        slab[:, dp_rank] = (
            num_tokens,
            desired_batch_desc.cg_mode.value,
            uniform_token_count or 0,
            max_query_len or -1,
            0,
            num_reqs,
            int(allow_skip_drafts),
        )
        tensor = torch.from_numpy(slab)
        group.cpu_all_reduce_(tensor)
        counts, modes, uniform, limits, _, requests, omit = tensor.tolist()
        if not seen:
            seen = True
            print("EP8_VOTE_SUM", dp_rank, flush=True)
        tokens = max(counts)
        if tokens == 0:
            return desc(cg_mode=cgm.NONE, num_tokens=0, num_reqs=0), None
        uniform_length = (
            uniform[0] if uniform[0] and uniform.count(uniform[0]) == 8 else None
        )
        eager = cgm(min(modes)) == cgm.NONE
        if eager:
            selected = desc(
                cg_mode=cgm.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desired_batch_desc.num_active_loras,
            )
        else:
            selected = cudagraph_manager.dispatch(
                num_reqs,
                tokens,
                uniform_length,
                num_active_loras=num_active_loras,
                max_query_len=None if -1 in limits else max(limits),
            )
            slab[0].fill(selected.num_tokens)
        return selected, state(
            num_tokens_across_dp=tensor[0],
            uniform_token_count=uniform_length,
            eager=eager,
            num_reqs=max(requests),
            skip_drafts=omit.count(1) == 8,
        )

    return vote
