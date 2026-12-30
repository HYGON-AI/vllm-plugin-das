# SPDX-License-Identifier: Apache-2.0
"""Reuse Core profiling with rank-local HCU V4.1 PCP dummy inputs."""
from contextlib import contextmanager, nullcontext

from vllm.logger import init_logger
from hcu_adapter.bridges.vllm_worker import Worker

from .profile_worker import WORKER, local_token_bound
from ..quantization.dsv41_channel_fp8 import _is_v41

# vLLM configures a non-propagating handler on the ``vllm`` namespace only.
logger = init_logger(f"vllm.{__name__}")


def uses_pcp_channel_fp8(config):
    """Whether this resolved config profiles rank-local PCP Channel-FP8 batches."""
    from .. import dsv4_prefill

    if dsv4_prefill.is_v4(config):
        if config.parallel_config.worker_cls != WORKER:
            return False
        dsv4_prefill.check_health()
        dsv4_prefill.validate(config)
        return True
    cfg = config
    p = cfg.parallel_config
    pcp_size = p.prefill_context_parallel_size
    backend = cfg.kernel_config.moe_backend
    return (
        (p.tensor_parallel_size, p.data_parallel_size, p.pipeline_parallel_size,
         p.decode_context_parallel_size) == (1, 1, 1, 1)
        and p.enable_expert_parallel
        and cfg.model_config.quantization == "hcu_dsv41_channel_fp8"
        and ((backend == "deep_gemm_mega_moe" and pcp_size in (4, 8))
             or (backend == "deep_gemm" and pcp_size == 8))
        and _is_v41(cfg.model_config.hf_config)
    )


def _compact_zeroing(meta):
    """Flatten only nonempty page tiles once, before any request arrives."""
    addresses, strides, sizes, chunks, width, segments = meta
    # A new Core layout must not silently truncate segments through zip.
    if any(getattr(t, "shape", None) != (segments,) for t in (addresses, strides, sizes)):
        return meta
    tiles = []
    for addr, stride, size in zip(addresses.tolist(), strides.tolist(), sizes.tolist()):
        # Core stores byte addresses but uses int32 units for strides and lengths.
        for offset in range(0, size, width):
            tiles.append((addr + 4 * offset, stride, min(width, size - offset)))
    if not tiles or len(tiles) >= segments * chunks:
        return meta
    columns = zip(*tiles)
    arrays = [old.new_tensor(values) for old, values in zip(meta[:3], columns)]
    logger.info_once("V4 Flash KV zeroing: %d -> %d active tiles per block",
                     segments * chunks, len(tiles))
    return (*arrays, 1, width, len(tiles))


def _tune_v4_zeroing(zeroer, *, compact=False):
    """Use wider stores per Core program without changing pages or masks."""
    from vllm.v1.worker.utils import KVBlockZeroer

    if type(zeroer) is not KVBlockZeroer:
        return
    meta = getattr(zeroer, "_meta", None)
    if not isinstance(meta, tuple) or len(meta) != 6:
        return
    addresses, strides, sizes, chunks, width, segments = meta
    if width != 1024 or chunks < 4:
        return
    # ceil(ceil(max_page/1024)/4) covers the same range. Core masks
    # every last chunk against its own segment's actual page length.
    zeroer._meta = (addresses, strides, sizes, (chunks + 3) // 4, 4096, segments)
    logger.info_once("V4 Flash Core KV zeroing: %d segments, %d chunks of %d -> %d of 4096",
                     segments, chunks, width, (chunks + 3) // 4)
    if compact:
        zeroer._meta = _compact_zeroing(zeroer._meta)


def _check_v4_collectives(runner, config):
    """Check the actual layer decisions once, before the first PCP forward."""
    import torch
    from vllm.distributed import get_pcp_group
    from ..environment import optional_custom_ops_allowed
    from ..models.dsv4_attention import V4Attention
    from .prefill_sample_rpc import install_rank_local_projection

    layers = tuple((m._bundle_kv, m._pair_scores) for m in runner.model.modules()
                   if isinstance(m, V4Attention))
    project = False
    if config.speculative_config is not None and optional_custom_ops_allowed():
        # Installing the sampler modifies Core classes for the entire process.
        draft = runner.speculator.model
        if draft.get_pcp_context_projector(config) is not None:
            project = install_rank_local_projection()
    group = get_pcp_group()
    policy = (layers, project)
    policies = [None] * group.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(policies, policy, group=group.cpu_group)
    if any(other != policy for other in policies):
        raise RuntimeError("V4 PCP ranks disagree on KV/score packing or DSpark projection")


@contextmanager
def _profile_global_draft(speculator, tokens):
    """Measure global DFlash context inside Core's peak tracker and draft lane."""
    propose = speculator.propose
    previous = vars(speculator).get("propose")

    def profile(*args, **kwargs):
        if kwargs.get("is_profile") and kwargs.get("skip_attn_for_dummy_run"):
            # The normal dummy pass uses local PCP rows. Mixed batches and
            # prompt logprobs can still restore *all* target and auxiliary rows.
            # Keep them live together through Core's cat, projection and KV norm.
            # last_hidden_states may be the preallocated, hc_mult-wide
            # MTP buffer. Sampling restores the post-hc_head target instead,
            # with the same width and dtype as each DSpark auxiliary state.
            aux = [x.new_zeros((tokens, x.shape[-1])) for x in kwargs["aux_hidden_states"]]
            hidden = aux[0].new_zeros(aux[0].shape)
            speculator._store_hidden_states(tokens, hidden, aux)
            # Slot mappings and cache pages do not exist yet. As in DFlash,
            # run the actual layer projections without writing dummy slots.
            speculator._precompute_context_kv(0, tokens, dummy_run=True)
            logger.info_once("V4 Flash DSpark: profiled %d global context rows "
                             "(%d aux, hidden width %d)", tokens, len(aux), hidden.shape[-1])
            del hidden, aux
        return propose(*args, **kwargs)

    speculator.propose = profile
    try:
        yield
    finally:
        if previous is None:
            del speculator.propose
        else:
            speculator.propose = previous


class HcuDSV41PcpWorker(Worker):
    def _uses_pcp_channel_fp8(self):
        return uses_pcp_channel_fp8(self.vllm_config)

    @property
    def randomize_dummy_inputs(self) -> bool:
        return super().randomize_dummy_inputs or self._uses_pcp_channel_fp8()

    def initialize_from_config(self, kv_cache_config):
        from .. import dsv4_prefill

        if dsv4_prefill.is_v4(self.vllm_config):
            from ..models.dsv4_attention import V4State

            runner = self.model_runner
            if not isinstance(runner.model_state, V4State) or runner.pcp_manager is None:
                raise RuntimeError("V4 prefill requires the PCP-aware MRV2 model state")
            runner.model_state.runner = runner
        result = super().initialize_from_config(kv_cache_config)
        if dsv4_prefill.is_v4(self.vllm_config):
            import torch
            if torch.cuda.get_device_properties(self.device).gcnArchName.startswith("gfx938"):
                from ..environment import _flag, optional_custom_ops_allowed
                _tune_v4_zeroing(
                    self.model_runner.kv_block_zeroer,
                    compact=(optional_custom_ops_allowed()
                             and _flag("HCU_DSV4_PCP_COMPACT_ZERO", default=True)),
                )
        return result

    def determine_available_memory(self):
        runner = self.model_runner
        # Replay pads each rank's retained rows to the global retained batch.
        # Core's global profile covers that padded batch and its MoE workspace.
        if (not self._uses_pcp_channel_fp8() or runner.pcp_manager is None
                or self.vllm_config.cache_config.swa_bounded_replay):
            return super().determine_available_memory()
        from .. import dsv4_prefill

        global_tokens = runner.max_num_tokens
        draft_profile = nullcontext()
        if dsv4_prefill.is_v4(self.vllm_config):
            _check_v4_collectives(runner, self.vllm_config)
            if self.vllm_config.speculative_config is not None:
                draft_profile = _profile_global_draft(runner.speculator, global_tokens)
        local_tokens = local_token_bound(
            global_tokens, runner.max_num_reqs,
            self.parallel_config.prefill_context_parallel_size)
        if self.rank == 0:
            logger.info(
                "HCU V4.1 PCP memory profile: global budget=%d, local bound=%d; "
                "Core workspace/cache budgets remain unchanged",
                global_tokens, local_tokens)
        # Core's profile_run uses this runner field to size its dummy batch.
        # The scheduler config and all Core cache/workspace preparation retain
        # their global budget. Real inference restores the original runner bound.
        runner.max_num_tokens = local_tokens
        try:
            with draft_profile:
                return super().determine_available_memory()
        finally:
            runner.max_num_tokens = global_tokens
