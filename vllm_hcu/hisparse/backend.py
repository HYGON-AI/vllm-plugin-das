# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Platform backend contract for HiSparse on HCU (gfx938).

Mirrors upstream ``vllm/v1/hisparse/backend.py`` (the class whose qualname the
platform returns from ``get_hisparse_backend_cls()``).  The 0.28.1 wheel has no
``vllm.v1.hisparse`` package, so the abstract contract is re-declared here with
identical primitive semantics; once the wheel-side port lands,
:class:`HCUHiSparseBackend` can subclass the upstream base unchanged.

Device data plane
-----------------
Upstream CUDA uses four compiled ``_C_cache_ops`` kernels
(``hisparse_resolve_residency`` / ``hisparse_invalidate_written_slots`` /
``hisparse_gather_plan`` / ``hisparse_gather_compact``).  The plugin now supplies CPU twins and opt-in Triton implementations (M8).
The device implementations are UNTESTED ON DEVICE; check_available still
refuses unsupported wheel/host-registration configurations.  The control plane (host pool bookkeeping, layout,
transfers) is device-agnostic and is what this package unblocks first.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

from . import compat


class HiSparseBackend(ABC):
    """Primitives the common HiSparse runtime/connector needs from a device.

    The method set and semantics are a 1:1 mirror of upstream
    ``vllm.v1.hisparse.backend.HiSparseBackend``.
    """

    #: HCU cannot share one pinned physical allocation across TP ranks yet
    #: (no ``host_registration_ranges`` in the 0.28.1 wheel).
    supports_shared_host_pool: bool = False
    stats_dtype = torch.uint64

    @abstractmethod
    def check_available(self) -> None:
        """Raise when this build cannot run HiSparse at all."""

    @abstractmethod
    def pin_tensor(self, tensor: torch.Tensor) -> None: ...

    @abstractmethod
    def unpin_tensor(self, tensor: torch.Tensor) -> None: ...

    @abstractmethod
    def create_cache_ops(self, runtime: Any) -> Any:
        """Return the device op namespace used by the runtime."""

    def validate_kv_cache_config(self, kv_cache_config: Any) -> None:
        """Validate device cache formats before allocating or pinning storage."""

    def prepare_kv_cache_views(
        self,
        kv_cache_config: Any,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
        """Adapt device views before runtime binding; retain allocation ownership."""

    @abstractmethod
    def create_ipc_event(self) -> Any: ...

    @abstractmethod
    def export_event(self, event: Any) -> Any: ...

    @abstractmethod
    def import_event(self, device: torch.device, handle: Any) -> Any: ...

    def gather_resident_rows(
        self, source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor
    ) -> None:
        """Copy resident rows into staging without changing their payload format."""
        rows = row_ids.to(torch.long).clamp_min(0)
        block_size = source.shape[1]
        payload = source[rows // block_size, rows % block_size]
        if payload.dtype != destination.dtype:
            payload = payload.contiguous().view(destination.dtype)
        destination.copy_(payload)

    @abstractmethod
    def is_current_stream_capturing(self) -> bool: ...

    @abstractmethod
    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        """Enqueue device-to-host copies on the current stream."""


class HCUHiSparseBackend(HiSparseBackend):
    """HCU implementation of the HiSparse device primitives.

    Implemented now (device-agnostic or torch-callable on ROCm/HCU):

    * host pin/unpin via :mod:`vllm_hcu.hisparse.compat`
    * capture detection (``torch.cuda.is_current_stream_capturing``)
    * ``gather_resident_rows`` (index_copy style gather, inherited)
    * ``swap_blocks_batch`` torch fallback (per-block ``copy_`` loop)

    Deliberately not implemented yet — must fail loudly:

    * device registration/stream integration and cross-rank completion
    * cross-process IPC events for the shared host pool
    """

    supports_shared_host_pool = False

    def check_available(self) -> None:
        blockers: list[str] = []
        if compat.hi_sparse_hot_manager_cls() is None:
            blockers.append(
                "wheel lacks vllm.v1.core.single_type_kv_cache_manager."
                "HiSparseHotManager"
            )
        if compat.hi_sparse_mla_index_group_cls() is None:
            blockers.append(
                "wheel lacks vllm.v1.attention.backends.mla.index_group."
                "HiSparseMLAIndexGroup"
            )
        if compat.host_registration_ranges() is None:
            blockers.append("no host memory registration ranges (HCU host_memory)")
        if blockers:
            raise RuntimeError(
                "HiSparse is not available on this build: " + "; ".join(blockers)
            )

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        compat.pin_tensor(tensor)

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        compat.unpin_tensor(tensor)

    def create_cache_ops(self, runtime: Any) -> Any:
        """[D] UNTESTED ON DEVICE. CPU inputs use tested torch reference ops."""
        from .decode_step import residency_enabled
        if not residency_enabled():
            raise NotImplementedError('HiSparse cache ops require VLLM_HCU_HISPARSE_RESIDENCY=1')
        from .triton import cache_ops
        return cache_ops(implementation=getattr(runtime, 'cache_ops_implementation', 'auto'))

    def create_ipc_event(self) -> Any:
        """[D] UNTESTED ON DEVICE. CPU event fallback: worker_state.CPUCompletionEvent.

        Cross-process host registrations are absent; use per-rank pools.
        """
        raise NotImplementedError(
            "HCU HiSparse IPC events are not enabled: shared host pools require "
            "cross-process event support that this build does not expose."
        )

    def export_event(self, event: Any) -> Any:
        raise NotImplementedError("see create_ipc_event")

    def import_event(self, device: torch.device, handle: Any) -> Any:
        raise NotImplementedError("see create_ipc_event")

    def is_current_stream_capturing(self) -> bool:
        return bool(torch.cuda.is_current_stream_capturing())

    def swap_blocks_batch(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor
    ) -> None:
        """Torch fallback for the compiled ``swap_blocks_batch`` op.

        ``src``/``dst`` are flat byte views of the packed caches; ``sizes`` hold
        the per-transfer byte counts.  Blocks are copied one by one on the
        current stream — correct, but slower than the compiled kernel; this is
        the reference path used to validate the control plane before the HCU
        kernel lands.
        """
        if src.numel() != dst.numel():
            raise ValueError(
                f"swap_blocks_batch needs equal byte views, got "
                f"{tuple(src.shape)} vs {tuple(dst.shape)}"
            )
        src_bytes = src.view(torch.uint8)
        dst_bytes = dst.view(torch.uint8)
        offset = 0
        for size in sizes.to(torch.long).tolist():
            if size < 0 or offset + size > src_bytes.numel():
                raise ValueError(f"bad transfer size {size} at offset {offset}")
            dst_bytes[offset : offset + size].copy_(
                src_bytes[offset : offset + size], non_blocking=True
            )
            offset += size


_BACKEND: HiSparseBackend | None = None


def get_hisparse_backend() -> HiSparseBackend:
    """Process-wide HCU HiSparse backend (upstream calls this per runtime)."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = HCUHiSparseBackend()
    return _BACKEND
