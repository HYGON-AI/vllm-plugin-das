# SPDX-License-Identifier: Apache-2.0
"""One-step Qwen4 GDN replay for the HCU v0.33 V2 runner.

DFlash3 retains four paged slots. DSpine2 b8 uses a compact running page
and records all verification lengths. Both commit the accepted state and
any crossed prefix checkpoint before migration and draft readback.
"""

import ctypes
import logging
from functools import wraps

import torch

logger = logging.getLogger(__name__)
MIN_BATCH = 8


def _rank_local_kv(transfer):
    # Only the built-in benchmark connector has no outgoing KV writes.
    # A real transfer may publish pages before postprocess_state commits.
    return transfer is None or (
        getattr(transfer, "kv_connector", None) == "DecodeBenchConnector"
        and getattr(transfer, "kv_role", None) == "kv_both"
        and not getattr(transfer, "kv_connector_module_path", None)
    )


def configure(cfg, *, dp2=False):
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    from .dspine2 import is_dspine2

    spec = cfg.speculative_config
    compact = spec.num_speculative_tokens == 7 and is_dspine2(spec)
    parallel = cfg.parallel_config
    if dp2 and not (
        parallel.data_parallel_size == 2
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and spec.method == "dflash"
        and spec.num_speculative_tokens == 3
        and not is_dspine2(spec)
        and not getattr(spec, "enable_adaptive_verification", False)
        and _rank_local_kv(cfg.kv_transfer_config)
    ):
        raise ValueError(
            "VLLM_HCU_GDN_REPLAY_DP2=1 requires DP=2, PCP=DCP=1, DFlash3 "
            "without adaptive verification and local KV or the built-in "
            "DecodeBenchConnector with kv_role=kv_both"
        )
    if not (
        spec.method == "dflash"
        and (spec.num_speculative_tokens == 3 or compact)
        and cfg.use_v2_model_runner
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and (dp2 or parallel.data_parallel_size == 1)
        and not getattr(parallel, "enable_dbo", False)
        and (dp2 or cfg.kv_transfer_config is None)
        and not getattr(cfg.cache_config, "kv_offloading_size", None)
        and cfg.cache_config.replayssm_buffer_len == 16
        and cfg.cache_config.enable_prefix_caching
        and 8 <= cfg.scheduler_config.max_num_seqs <= 64
    ):
        raise ValueError(
            "Qwen4 replay requires V2, DFlash3 or DSpine2 b8, TP=PP=1, "
            "DP=1 with local KV unless VLLM_HCU_GDN_REPLAY_DP2=1, "
            "8-64 sequences, FP32 SSM, prefix caching, no DBO and default buffer length"
        )
    # Core resolves the HF SSM preference first. A remaining "auto" inherits
    # the convolution cache dtype, which can be BF16 even on a W8A8 model.
    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        cfg.model_config.dtype,
        cfg.cache_config.mamba_cache_dtype,
        cfg.cache_config.mamba_ssm_cache_dtype,
    )
    if dtypes != (torch.bfloat16, torch.float32):
        raise ValueError(
            "Qwen4 GDN replay requires BF16 convolution and FP32 SSM caches, "
            f"got {dtypes}. Set --mamba-cache-dtype bfloat16 "
            "--mamba-ssm-cache-dtype float32."
        )
    # Stock 0.33 only implements the Mamba2 allocator. Select our own
    # lifecycle instead, and separate compiled graphs from the direct path.
    if compact:
        spec._hcu_dspine_replay7 = True
    if dp2:
        spec._hcu_qwen4_replay_dp2 = True
    spec._hcu_qwen4_replay = True
    cfg.cache_config.use_replayssm = False


def validate_buffers(rows, history, state, requests, width=4):
    capacity = rows.size(0)
    if not (
        0 < requests <= capacity
        and rows.shape == (capacity, 5)
        and rows.dtype == torch.int64
        and history is not None
        and width in (4, 8)
        and history.shape == (capacity, width, 32, 260)
        and history.dtype == state.dtype == torch.float32
        and state.shape[1:] == (32, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and rows.device == history.device == state.device
        and rows.is_contiguous()
        and history.is_contiguous()
    ):
        raise ValueError("invalid Qwen4 GDN replay buffer layout")


class _Replay:
    width = 4
    symbol = "gdn_replay_commit"
    extra = ()

    def __init__(self, model, capacity, device):
        from .qwen4_new_kernels import _selected_gdn_decode

        decode = _selected_gdn_decode()
        lib = getattr(decode, "_replay_lib", None)
        self.commit = getattr(lib, self.symbol, None)
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        layers = [
            layer
            for layer in model.modules()
            if getattr(layer, "_hcu_fused_gdn_mtp_enabled", False)
        ]
        if (
            arch != "gfx936"
            or self.commit is None
            or not layers
            or not all(
                layer.num_k_heads == 16
                and layer.num_v_heads == 32
                and layer.tp_size == 1
                and layer.conv1d.bias is None
                and layer.activation in ("silu", "swish")
                for layer in layers
            )
        ):
            raise ValueError(
                f"Qwen4 GDN replay requires gfx936, 16/32 heads and HIP NT {self.symbol}"
            )
        self.layers = layers
        self.commit.argtypes = (
            [ctypes.c_void_p] * (6 if self.width == 8 else 5)
            + [ctypes.c_int] * (5 if self.width == 8 else 4)
            + [ctypes.c_void_p]
        )
        self.commit.restype = ctypes.c_int
        self.rows = torch.zeros(
            len(layers), capacity, 5, device=device, dtype=torch.int64
        )
        self.history = torch.empty(
            len(layers),
            capacity,
            self.width,
            32,
            260,
            device=device,
            dtype=torch.float32,
        )
        self.active = False
        for i, layer in enumerate(layers):
            layer._hcu_gdn_replay = self.rows[i], self.history[i]
            layer._hcu_gdn_replay_decode = decode
        logger.warning("Qwen4 GDN one-step replay enabled for %d layers", len(layers))

    def begin(self, batch):
        # A captured graph can have more rows than real requests. Clear all
        # pointers on every potential replay, including after a dummy run.
        # Mirror V2's decode classification, including one-token prefix
        # extensions. A record requires a target token plus three drafts.
        # CPU draft counts are upper bounds under adaptive verification.
        self.active = (
            batch.num_reqs_after_padding >= MIN_BATCH
            and batch.decode_graph_eligible
            and batch.num_draft_tokens >= 3
            and batch.num_draft_tokens_per_req is not None
            and int(batch.num_draft_tokens_per_req.max()) >= 3
        )
        if self.active:
            self.rows.zero_()

    def finish(self, mapping, sampled, computed, block_size):
        if not self.active:
            return
        self.active = False
        n = mapping.numel()
        if not n or (isinstance(sampled, int) and sampled == 0):
            return  # chunked prefill without sampling
        self._commit(mapping, sampled, computed, block_size)

    def _commit(self, mapping, sampled, computed, block_size):
        n = mapping.numel()
        if (
            not isinstance(sampled, torch.Tensor)
            or computed is None
            or sampled.numel() < n
            or computed.numel() < n
            or not (
                mapping.device == sampled.device == computed.device == self.rows.device
            )
        ):
            raise RuntimeError("invalid Qwen4 GDN acceptance metadata")
        sampled = sampled.to(torch.int32).contiguous()
        mapping = mapping.to(torch.int64).contiguous()
        computed = computed.to(torch.int32).contiguous()
        layers, capacity = self.rows.shape[:2]
        rc = self.commit(
            self.rows.data_ptr(),
            self.history.data_ptr(),
            sampled.data_ptr(),
            mapping.data_ptr(),
            computed.data_ptr(),
            *self.extra,
            capacity,
            layers,
            n,
            block_size,
            torch.cuda.current_stream(self.rows.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"Qwen4 GDN replay commit failed: {rc}")


class _RankLocalReplay(_Replay):
    """Commit the real request rows on this DP rank, independently of its peer."""

    def begin(self, batch):
        # DP padding can select a larger FULL graph than the local CPU batch
        # suggests. Only the HIP kernel knows which rows it actually deferred.
        # Clear the entire address table, including rows left by dummy graphs.
        self.rows.zero_()
        n = batch.num_reqs
        self.active = False
        if not n:
            return
        # idx_mapping_np is the CPU source for Core's nonblocking H2D copy.
        # Validate the request pool bound without reading back GPU tensors.
        ids = batch.idx_mapping_np
        if (
            not 0 < n <= self.rows.size(1)
            or ids.shape != (n,)
            or ids.min() < 0
        ):
            raise RuntimeError("invalid rank-local GDN request mapping")
        self.num_reqs = n
        self.required_slots = int(ids.max()) + 1
        self.prefill_extension = batch.prefill_runs_as_decode_np
        self.active = True

    def finish(self, mapping, sampled, computed, block_size):
        if not self.active:
            return
        self.active = False
        n = self.num_reqs
        # PP=1 always supplies post-update counts, even for prefill. Do not
        # silently drop a deferred write if the runner contract changes.
        if (
            not all(
                isinstance(t, torch.Tensor)
                and t.ndim == 1
                and t.dtype in (torch.int32, torch.int64)
                for t in (mapping, sampled, computed)
            )
            or mapping.numel() != n
            or sampled.numel() < n
            or computed.numel() < self.required_slots
            or block_size < self.width
        ):
            raise RuntimeError("invalid rank-local GDN acceptance metadata")
        # A one-token extension routed through a four-token graph can include
        # placeholder drafts. An intermediate prompt token advances SSM even
        # if no token was sampled. Keep Core's original counters untouched.
        mask = self.prefill_extension
        if mask is not None and mask.any():
            if mask.shape != (n,):
                raise RuntimeError("invalid rank-local GDN prefill mask")
            extension = torch.from_numpy(mask).to(sampled.device, non_blocking=True)
            counts = sampled[:n]
            sampled = torch.where(extension & (counts == 0), 1, counts)
        # No host sync or DP collective. Unrecorded/short rows have null src.
        self._commit(mapping, sampled, computed, block_size)


def install():
    from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState as State

    if getattr(State, "_hcu_replay_installed", False):
        return
    init, pre, post = State.__init__, State.preprocess_state, State.postprocess_state

    @wraps(init)
    def initialize(self, vllm_config, model, encoder_cache, device):
        init(self, vllm_config, model, encoder_cache, device)
        self._replay = None
        if getattr(vllm_config.speculative_config, "_hcu_qwen4_replay", False):
            if not self._align_mode:
                raise ValueError("Qwen4 GDN replay requires aligned prefix caching")
            replay_type = _Replay
            if getattr(vllm_config.speculative_config, "_hcu_qwen4_replay_dp2", False):
                replay_type = _RankLocalReplay
                logger.warning("Qwen4 GDN DP2 rank-local replay enabled")
            elif getattr(vllm_config.speculative_config, "_hcu_dspine_replay7", False):
                from .qwen4_replay7 import CompactReplay, install_specs

                install_specs()
                replay_type = CompactReplay
            self._replay = replay_type(model, self.max_num_reqs, device)

    @wraps(pre)
    def preprocess(self, input_batch, *args, **kwargs):
        result = pre(self, input_batch, *args, **kwargs)
        if self._replay is not None:
            self._replay.begin(input_batch)
        return result

    @wraps(post)
    def postprocess(self, idx_mapping, num_sampled, num_computed_tokens=None):
        if self._replay is not None:
            self._replay.finish(
                idx_mapping,
                num_sampled,
                num_computed_tokens,
                self._mamba_spec.block_size,
            )
        return post(self, idx_mapping, num_sampled, num_computed_tokens)

    State.__init__ = initialize
    State.preprocess_state = preprocess
    State.postprocess_state = postprocess
    from .qwen4_replay7 import install_compact

    install_compact(State)
    State._hcu_replay_installed = True
