# SPDX-License-Identifier: Apache-2.0
"""One-step Qwen4 GDN replay for the HCU v0.33 V2 runner.

Keep Core's four paged slots. During verification, log FP32 rank-one updates
instead of spilling four matrices. Resolve the accepted state and any crossed
prefix checkpoint on the same stream before Core can migrate either page.
"""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import ctypes
import logging
import os
from functools import wraps
from hashlib import sha256
from pathlib import Path

import torch

from .environment import gdn_decode_backend

logger = logging.getLogger(__name__)
_LIBRARY = Path(__file__).parent / "_gfx936/libqwen4_gdn_replay.so"
MIN_BATCH = 8


def configure(cfg):
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    spec = cfg.speculative_config
    parallel = cfg.parallel_config
    if not (
        spec is not None
        and spec.method in ("mtp", "dflash")
        and cfg.model_config.dtype == torch.bfloat16
        and gdn_decode_backend() == "hcu-aiter"
        and os.getenv("VLLM_GDN_DECODE_KERNEL", "").strip().lower() != "triton"
        and spec.num_speculative_tokens == 3
        and uses_gpu_model_runner(cfg)
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and not getattr(parallel, "enable_dbo", False)
        and cfg.kv_transfer_config is None
        and not getattr(cfg.cache_config, "kv_offloading_size", None)
        and cfg.cache_config.replayssm_buffer_len == 16
        and cfg.cache_config.enable_prefix_caching
        and 8 <= cfg.scheduler_config.max_num_seqs <= 64
    ):
        raise ValueError(
            "Qwen4 --use-replayssm requires V2, BF16, hcu-aiter decode, MTP3 or DFlash3, TP=PP=DP=1, "
            "8-64 sequences, FP32 SSM, local prefix caching, no DBO and default buffer length"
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
    if not _LIBRARY.is_file():
        raise ValueError(
            "Qwen4 ReplaySSM needs a plugin built with HCU_BUILD_QWEN4_GFX936=1"
        )
    spec._hcu_qwen4_replay = sha256(_LIBRARY.read_bytes()).hexdigest()
    cfg.cache_config.use_replayssm = False


def validate_buffers(rows, history, state, requests):
    capacity = rows.size(0)
    if not (
        0 < requests <= capacity
        and rows.shape == (capacity, 5)
        and rows.dtype == torch.int64
        and history is not None
        and history.shape == (capacity, 4, 32, 260)
        and history.dtype == state.dtype == torch.float32
        and state.shape[1:] == (32, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and rows.device == history.device == state.device
        and rows.is_contiguous()
        and history.is_contiguous()
    ):
        raise ValueError("invalid Qwen4 GDN replay buffer layout")


class _Layer:
    """Called inside Core's existing opaque GDN operation."""

    def __init__(self, launch, rows, history, workspace):
        self.launch = launch
        self.rows = rows
        self.history = history
        self.q, self.k = workspace.unbind()

    def decode(self, layer, qkv, b, a, out, conv_update):
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        metadata = get_forward_context().attn_metadata
        m = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        if (
            m is None
            or m.num_prefills
            or m.num_decodes
            or m.spec_sequence_masks is None
            or m.num_spec_decodes < MIN_BATCH
        ):
            return False
        n, length = m.num_spec_decodes, m.num_actual_tokens
        slots = m.spec_state_indices_tensor
        if (
            n > self.rows.size(0)
            or length > self.q.size(0)
            or slots is None
            or slots.ndim != 2
            or slots.shape[1] != 4
            or slots.shape[0] < n
            or m.spec_query_start_loc is None
            or m.spec_query_start_loc.numel() < n + 1
            or m.num_accepted_tokens is None
            or m.num_accepted_tokens.numel() < n
        ):
            raise ValueError("Invalid Qwen4 ReplaySSM speculative metadata")
        conv, state = layer.kv_cache
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        validate_buffers(self.rows, self.history, state, n)
        weights = layer.conv1d.weight.squeeze(1)
        if not (
            qkv.dtype
            == conv.dtype
            == weights.dtype
            == a.dtype
            == b.dtype
            == out.dtype
            == torch.bfloat16
            and layer.dt_bias.dtype in (torch.bfloat16, torch.float32, torch.float16)
            and layer.A_log.dtype == torch.float32
            and qkv.shape[1] == 8192
            and a.shape[1] == b.shape[1] == 32
            and out.shape[1:] == (32, 128)
            and conv.shape[1] == 8192
            and weights.shape == (8192, 4)
            and qkv.stride(-1) == a.stride(-1) == b.stride(-1) == 1
            and 0 < length <= min(qkv.size(0), a.size(0), b.size(0), out.size(0))
            and out.is_contiguous()
        ):
            raise ValueError("Unsupported Qwen4 ReplaySSM input layout")
        slots = slots[:n].int().contiguous()
        cu = m.spec_query_start_loc[: n + 1].int().contiguous()
        accepted = m.num_accepted_tokens[:n].int().contiguous()
        # Use exactly the update provider bound by Core. Its BF16 product
        # rounding matters before cancellation, SiLU and L2 normalization.
        # No fallback is allowed after this call updates the convolution cache.
        projected = conv_update(
            qkv[:length],
            conv,
            weights,
            layer.conv1d.bias,
            layer.activation,
            conv_state_indices=slots[:, 0],
            num_accepted_tokens=accepted,
            query_start_loc=cu,
            max_query_len=slots.size(-1),
            validate_data=False,
        )
        if (
            projected.shape != (length, 8192)
            or projected.dtype != torch.bfloat16
            or projected.device != state.device
            or projected.stride(-1) != 1
        ):
            raise ValueError("Invalid Qwen4 ReplaySSM convolution result")
        tensors = (
            projected,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            slots,
            cu,
            accepted,
            state,
            self.q,
            self.k,
            out,
        )
        rc = self.launch(
            *(t.data_ptr() for t in tensors),
            n,
            length,
            {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[
                layer.dt_bias.dtype
            ],
            projected.stride(0),
            a.stride(0),
            b.stride(0),
            state.stride(0),
            torch.cuda.current_stream(qkv.device).cuda_stream,
            self.rows.data_ptr(),
            self.history.data_ptr(),
        )
        if rc:
            raise RuntimeError(f"Qwen4 ReplaySSM launch failed: {rc}")
        return True


class _Replay:
    def __init__(self, model, capacity, device):
        lib = ctypes.CDLL(str(_LIBRARY))
        self.commit = lib.gdn_replay_commit
        self.launch = lib.qwen4_gdn_verify
        self.launch.argtypes = (
            [ctypes.c_void_p] * 12
            + [ctypes.c_int] * 3
            + [ctypes.c_int64] * 4
            + [ctypes.c_void_p] * 3
        )
        self.launch.restype = ctypes.c_int
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        layers = [
            layer
            for layer in model.modules()
            if getattr(layer, "_hcu_gdn_decode_owner", False)
        ]
        if (
            arch != "gfx936"
            or not layers
            or not all(
                layer.num_k_heads == 16
                and layer.num_v_heads == 32
                and layer.tp_size == 1
                and not layer.gqa_interleaved_layout
                and layer.head_k_dim == layer.head_v_dim == 128
                and layer.conv_kernel_size == 4
                and layer.conv1d.bias is None
                and layer.activation in ("silu", "swish")
                for layer in layers
            )
        ):
            raise ValueError(
                "Qwen4 GDN replay requires gfx936, 16/32 heads and the SSM replay library"
            )
        self.commit.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        self.commit.restype = ctypes.c_int
        self.rows = torch.zeros(
            len(layers), capacity, 5, device=device, dtype=torch.int64
        )
        self.history = torch.empty(
            len(layers), capacity, 4, 32, 260, device=device, dtype=torch.float32
        )
        self.active = False
        # All layers execute on one stream. Allocate once before graph capture.
        work = torch.empty(2, capacity * 4, 16, 128, dtype=torch.float32, device=device)
        for i, layer in enumerate(layers):
            layer._hcu_gdn_replay = _Layer(
                self.launch, self.rows[i], self.history[i], work
            )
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
        if not self.active or not mapping.numel():
            return
        self.active = False
        n = mapping.numel()
        if isinstance(sampled, int) and sampled == 0:
            return  # chunked prefill without sampling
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
            capacity,
            layers,
            n,
            block_size,
            torch.cuda.current_stream(self.rows.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"Qwen4 GDN replay commit failed: {rc}")


def _install_config():
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig as Config,
    )

    original = Config.verify_and_update_config
    if getattr(original, "_hcu_replay_installed", False):
        return
    compute = SpeculativeConfig.compile_factors

    @wraps(original)
    def verify(vllm_config):
        # Preserve Core's speculative method admission and cache dtype defaults.
        original(vllm_config)
        if vllm_config.cache_config.use_replayssm:
            configure(vllm_config)

    @wraps(compute)
    def compile_factors(self):
        base = compute(self)
        key = getattr(self, "_hcu_qwen4_replay", None)
        if not key:
            return base
        # Leave normalization and cache key generation to the Core.
        return {**base, "hcu_qwen4_gdn_replay_v2": key}

    verify._hcu_replay_installed = True
    Config.verify_and_update_config = staticmethod(verify)
    SpeculativeConfig.compile_factors = compile_factors


def install():
    from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState as State

    _install_config()
    if getattr(State, "_hcu_replay_installed", False):
        return
    init, pre, post = State.__init__, State.preprocess_state, State.postprocess_state

    @wraps(init)
    def initialize(self, vllm_config, model, encoder_cache, device):
        init(self, vllm_config, model, encoder_cache, device)
        self._hcu_qwen4_replay = None
        if getattr(vllm_config.speculative_config, "_hcu_qwen4_replay", False):
            if not self._align_mode:
                raise ValueError("Qwen4 GDN replay requires aligned prefix caching")
            self._hcu_qwen4_replay = _Replay(model, self.max_num_reqs, device)

    @wraps(pre)
    def preprocess(self, input_batch, *args, **kwargs):
        result = pre(self, input_batch, *args, **kwargs)
        if self._hcu_qwen4_replay is not None:
            self._hcu_qwen4_replay.begin(input_batch)
        return result

    @wraps(post)
    def postprocess(self, idx_mapping, num_sampled, num_computed_tokens=None):
        if self._hcu_qwen4_replay is not None:
            self._hcu_qwen4_replay.finish(
                idx_mapping,
                num_sampled,
                num_computed_tokens,
                self._mamba_spec.block_size,
            )
        return post(self, idx_mapping, num_sampled, num_computed_tokens)

    State.__init__ = initialize
    State.preprocess_state = preprocess
    State.postprocess_state = postprocess
    State._hcu_replay_installed = True
