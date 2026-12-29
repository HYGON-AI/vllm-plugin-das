# SPDX-License-Identifier: Apache-2.0
"""Pure-HIP 2-GPU HSW IPC AllGather & ReduceScatter for vLLM AgRsAll2AllManager."""

from __future__ import annotations

import ctypes
import functools
import logging
import math
import os
import subprocess
from contextlib import suppress
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger("vllm.hcu_das_ipc_agrs")


def _default_lib_path() -> Path | None:
    path = os.environ.get("VLLM_HCU_IPC_AGRS_LIB")
    override = Path(path).expanduser() if path is not None else None
    if override is not None and override.is_file():
        return override
    # Both the prebuilt library and the bundled build script target only gfx936.
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        return None
    if override is not None:
        return override
    packaged = Path(__file__).resolve().parent / "_gfx936" / "libipc_agrs_v1.so"
    if packaged.is_file():
        return packaged
    return Path("~/.local/lib/vllm-hcu/libipc_agrs_v1.so").expanduser()


@functools.lru_cache(maxsize=1)
def _load_ipc_agrs_lib():
    if os.environ.get("VLLM_HCU_IPC_AGRS", "1") == "0":
        return None
    lib_path = _default_lib_path()
    if lib_path is None:
        return None
    if not lib_path.is_file():
        build_sh = Path(__file__).resolve().parent / "csrc" / "ipc_agrs" / "build.sh"
        if build_sh.is_file():
            try:
                subprocess.run(
                    ["bash", str(build_sh), str(lib_path)],
                    check=True,
                    capture_output=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                logger.warning("Failed to build ipc_agrs (%s): %s", build_sh, exc)
                return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.ipc_alloc_uncached.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
        ]
        lib.ipc_alloc_uncached.restype = ctypes.c_int

        lib.ipc_open_handle.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.ipc_open_handle.restype = ctypes.c_int

        lib.ipc_close_handle.argtypes = [ctypes.c_void_p]
        lib.ipc_close_handle.restype = ctypes.c_int

        lib.ipc_free_uncached.argtypes = [ctypes.c_void_p]
        lib.ipc_free_uncached.restype = ctypes.c_int

        lib.ipc_all_gather_2gpu_launch.argtypes = (
            [ctypes.c_int]
            + [ctypes.c_void_p] * 8
            + [ctypes.c_int32] * 4
            + [ctypes.c_void_p] * 5
            + [ctypes.c_int32] * 2
            + [ctypes.c_int64] * 2
            + [ctypes.c_int32] * 2
            + [ctypes.c_void_p]
        )
        lib.ipc_all_gather_2gpu_launch.restype = ctypes.c_int

        lib.ipc_reduce_scatter_bf16_2gpu_launch.argtypes = (
            [ctypes.c_void_p] * 7
            + [ctypes.c_int32] * 3
            + [ctypes.c_int64] * 2
            + [ctypes.c_int32] * 2
            + [ctypes.c_void_p]
        )
        lib.ipc_reduce_scatter_bf16_2gpu_launch.restype = ctypes.c_int

        lib.ipc_masked_moe_sum_rs_bf16_2gpu_launch.argtypes = (
            [ctypes.c_void_p] * 2
            + [ctypes.c_int32]
            + [ctypes.c_void_p] * 7
            + [ctypes.c_int32] * 5
            + [ctypes.c_int64] * 2
            + [ctypes.c_int32] * 2
            + [ctypes.c_void_p]
        )
        lib.ipc_masked_moe_sum_rs_bf16_2gpu_launch.restype = ctypes.c_int

        lib.ipc_quant_ag_2gpu_launch.argtypes = (
            [ctypes.c_void_p] * 7
            + [ctypes.c_int32] * 2
            + [ctypes.c_void_p] * 5
            + [ctypes.c_int32] * 2
            + [ctypes.c_int64] * 2
            + [ctypes.c_int32] * 2
            + [ctypes.c_void_p]
        )
        lib.ipc_quant_ag_2gpu_launch.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load ipc_agrs (%s): %s", lib_path, exc)
        return None

    logger.info("Qwen4 loaded pure-HIP 2-GPU HSW IPC AG+RS (%s)", lib_path)
    return lib


def _row_bytes(t: torch.Tensor) -> int:
    return math.prod(t.shape[1:]) * t.element_size()


class IpcAgRs2Gpu:
    """Graph-capturable 2-GPU HSW IPC AllGather & BF16 ReduceScatter communicator."""

    NBLOCKS = 64
    MAX_TENSORS = 4

    def __init__(
        self,
        lib,
        cpu_group,
        device: torch.device,
        region_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self.lib = lib
        self.cpu_group = cpu_group
        self.device = device
        self.rank = dist.get_rank(group=cpu_group)
        self.world_size = dist.get_world_size(group=cpu_group)
        if self.world_size != 2:
            raise ValueError(f"IpcAgRs2Gpu requires world_size=2, got {self.world_size}")

        self.region_bytes = region_bytes
        self.slot_bytes = region_bytes * 2
        self._data_bytes = 2 * self.slot_bytes
        self._flag_bytes = 2 * self.NBLOCKS * 8

        self._owned: list[int] = []
        self._imported: list[int] = []
        self.closed = False

        with torch.cuda.device(device):
            self.data_ptrs = self._share_buffer(self._data_bytes)
            self.flag_ptrs = self._share_buffer(self._flag_bytes)
            self.call_cnts = torch.zeros(self.NBLOCKS, dtype=torch.int64, device=device)
            torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def _share_buffer(self, nbytes: int) -> list[int]:
        ptr = ctypes.c_void_p()
        handle = ctypes.create_string_buffer(64)
        rc = self.lib.ipc_alloc_uncached(nbytes, ctypes.byref(ptr), handle)
        if rc != 0:
            raise RuntimeError(f"ipc_alloc_uncached({nbytes}) failed: rc={rc}")
        self._owned.append(ptr.value)

        handles: list[bytes | None] = [None, None]
        dist.all_gather_object(handles, handle.raw, group=self.cpu_group)

        ptrs = [0, 0]
        for r in range(2):
            if r == self.rank:
                ptrs[r] = ptr.value
            else:
                p = ctypes.c_void_p()
                rc = self.lib.ipc_open_handle(handles[r], ctypes.byref(p))
                if rc != 0:
                    raise RuntimeError(f"ipc_open_handle(rank={r}) failed: rc={rc}")
                self._imported.append(p.value)
                ptrs[r] = p.value
        return ptrs

    def can_all_gather(self, tensors: list[torch.Tensor], sizes: list[int]) -> bool:
        if self.closed or len(sizes) != 2 or not (1 <= len(tensors) <= self.MAX_TENSORS):
            return False
        s0, s1 = sizes[0], sizes[1]
        if s0 < 0 or s1 < 0 or (s0 == 0 and s1 == 0):
            return False
        max_s = max(s0, s1)
        packed = 0
        for t in tensors:
            if not t.is_cuda or t.dim() < 1 or t.shape[0] != sizes[self.rank]:
                return False
            rb = _row_bytes(t)
            if rb == 0 or (rb & 3) != 0:
                return False
            packed += ((max_s * rb) + 15) & ~15
        return packed <= self.region_bytes

    def all_gatherv(
        self, tensors: list[torch.Tensor], sizes: list[int]
    ) -> list[torch.Tensor]:
        s0, s1 = sizes[0], sizes[1]
        total = s0 + s1
        prepared: list[torch.Tensor] = []
        for t in tensors:
            c = t.contiguous()
            if (c.storage_offset() * c.element_size()) & 3:
                c = c.clone()
            prepared.append(c)

        outs = [
            torch.empty((total,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
            for t in prepared
        ]

        in_ptrs = [0, 0, 0, 0]
        out_ptrs = [0, 0, 0, 0]
        rbs = [0, 0, 0, 0]
        for i, (inp, out) in enumerate(zip(prepared, outs)):
            in_ptrs[i] = inp.data_ptr()
            out_ptrs[i] = out.data_ptr()
            rbs[i] = _row_bytes(inp)

        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.ipc_all_gather_2gpu_launch(
            len(prepared),
            in_ptrs[0], in_ptrs[1], in_ptrs[2], in_ptrs[3],
            out_ptrs[0], out_ptrs[1], out_ptrs[2], out_ptrs[3],
            rbs[0], rbs[1], rbs[2], rbs[3],
            self.data_ptrs[0], self.data_ptrs[1],
            self.flag_ptrs[0], self.flag_ptrs[1],
            self.call_cnts.data_ptr(),
            s0, s1,
            self.slot_bytes, self.region_bytes,
            self.rank, self.NBLOCKS,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"ipc_all_gather_2gpu_launch failed: rc={rc}")
        return outs

    def can_reduce_scatter(
        self, hidden_states: torch.Tensor, sizes: list[int]
    ) -> bool:
        if self.closed or len(sizes) != 2:
            return False
        s0, s1 = sizes[0], sizes[1]
        if s0 < 0 or s1 < 0 or (s0 == 0 and s1 == 0):
            return False
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.dim() != 2
            or hidden_states.shape[0] != s0 + s1
        ):
            return False
        H = hidden_states.shape[1]
        if H == 0 or (H & 7) != 0:
            return False
        return max(s0, s1) * H * 2 <= self.region_bytes

    def reduce_scatterv_into(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        sizes: list[int],
    ) -> torch.Tensor:
        s0, s1 = sizes[0], sizes[1]
        inp = hidden_states.contiguous()
        H = inp.shape[1]
        assert output.is_contiguous(), "IPC reduce_scatter output must be contiguous"
        assert output.shape == (sizes[self.rank], H)
        assert output.dtype == torch.bfloat16

        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.ipc_reduce_scatter_bf16_2gpu_launch(
            inp.data_ptr(),
            output.data_ptr(),
            self.data_ptrs[0], self.data_ptrs[1],
            self.flag_ptrs[0], self.flag_ptrs[1],
            self.call_cnts.data_ptr(),
            s0, s1, H,
            self.slot_bytes, self.region_bytes,
            self.rank, self.NBLOCKS,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"ipc_reduce_scatter_bf16_2gpu_launch failed: rc={rc}")
        return output

    def masked_moe_sum_reduce_scatterv_into(
        self,
        second: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        global_num_experts: int,
        output: torch.Tensor,
        sizes: list[int],
    ) -> torch.Tensor:
        s0, s1 = sizes[0], sizes[1]
        H = second.shape[2]
        top_k = second.shape[1]
        assert output.is_contiguous() and output.dtype == torch.bfloat16
        assert output.shape == (sizes[self.rank], H)
        assert second.is_contiguous() and second.dtype == torch.bfloat16
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.ipc_masked_moe_sum_rs_bf16_2gpu_launch(
            second.data_ptr(),
            topk_ids.data_ptr(),
            1 if topk_ids.dtype == torch.int64 else 0,
            expert_map.data_ptr() if expert_map is not None else 0,
            output.data_ptr(),
            self.data_ptrs[0], self.data_ptrs[1],
            self.flag_ptrs[0], self.flag_ptrs[1],
            self.call_cnts.data_ptr(),
            s0, s1,
            top_k, H, global_num_experts,
            self.slot_bytes, self.region_bytes,
            self.rank, self.NBLOCKS,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"ipc_masked_moe_sum_rs_bf16_2gpu_launch failed: rc={rc}")
        return output

    def quant_all_gatherv(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        sizes: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s0, s1 = sizes[0], sizes[1]
        total = s0 + s1
        x = hidden_states.contiguous()
        w = topk_weights.contiguous()
        ids = topk_ids.contiguous()
        rb_w = _row_bytes(w)
        rb_ids = _row_bytes(ids)
        out_q = torch.empty((total, 2048), dtype=torch.int8, device=x.device)
        out_scale = torch.empty((total, 1), dtype=torch.float32, device=x.device)
        out_w = torch.empty((total,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device)
        out_ids = torch.empty((total,) + tuple(ids.shape[1:]), dtype=ids.dtype, device=ids.device)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self.lib.ipc_quant_ag_2gpu_launch(
            x.data_ptr(), w.data_ptr(), ids.data_ptr(),
            out_q.data_ptr(), out_scale.data_ptr(), out_w.data_ptr(), out_ids.data_ptr(),
            rb_w, rb_ids,
            self.data_ptrs[0], self.data_ptrs[1],
            self.flag_ptrs[0], self.flag_ptrs[1],
            self.call_cnts.data_ptr(),
            s0, s1,
            self.slot_bytes, self.region_bytes,
            self.rank, self.NBLOCKS,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"ipc_quant_ag_2gpu_launch failed: rc={rc}")
        return out_q, out_scale, out_w, out_ids

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        with suppress(Exception):
            torch.cuda.synchronize(self.device)
        for p in self._imported:
            with suppress(Exception):
                self.lib.ipc_close_handle(p)
        self._imported.clear()
        for p in self._owned:
            with suppress(Exception):
                self.lib.ipc_free_uncached(p)
        self._owned.clear()


def _get_or_init_comm(manager, dist_group, device: torch.device, lib) -> IpcAgRs2Gpu | None:
    comms = getattr(manager, "_hcu_ipc_comms", None)
    if comms is None:
        comms = {}
        manager._hcu_ipc_comms = comms
    key = id(dist_group)
    if key in comms:
        return comms[key]
    # Never allocate/exchange IPC handles during CUDA Graph capture!
    if torch.cuda.is_current_stream_capturing():
        return None
    if dist_group.world_size != 2:
        comms[key] = None
        return None
    from vllm.distributed.parallel_state import in_the_same_node_as

    if not all(in_the_same_node_as(dist_group.cpu_group, source_rank=0)):
        comms[key] = None
        return None
    try:
        comm = IpcAgRs2Gpu(lib, dist_group.cpu_group, device)
    except Exception as exc:
        logger.warning("Failed to initialize 2-GPU HSW IPC AG+RS: %s", exc)
        comms[key] = None
        return None
    comms[key] = comm
    logger.info(
        "Qwen4 enabled pure-HIP 2-GPU HSW IPC AG+RS on group '%s' (rank=%d, region=%d MB)",
        getattr(dist_group, "unique_name", "unknown"),
        comm.rank,
        comm.region_bytes // (1024 * 1024),
    )
    return comm


def _norm_sizes(sizes) -> list[int]:
    if isinstance(sizes, torch.Tensor):
        return [int(x) for x in sizes.tolist()]
    return [int(x) for x in sizes]


def _can_dispatch_int8(config) -> bool:
    # Only the Qwen4 AITER INT8 experts consume _hcu_prequant. Other backends
    # need real BF16 activations, even when their hidden width is also 2048.
    if getattr(getattr(config, "kernel_config", None), "moe_backend", None) != "aiter":
        return False
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    if getattr(hf, "model_type", None) not in (
        "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text",
    ):
        return False
    schemes = getattr(getattr(config, "quant_config", None), "target_scheme_map", None)
    if not isinstance(schemes, dict):
        return False
    scheme = schemes.get("RoutedExperts", schemes.get("Linear"))
    if not isinstance(scheme, dict):
        return False
    weight, act = scheme.get("weights"), scheme.get("input_activations")
    return (
        all(
            getattr(q, "type", None) == "int"
            and getattr(q, "num_bits", None) == 8
            and getattr(q, "symmetric", False)
            for q in (weight, act)
        )
        and getattr(weight, "dynamic", None) is False
        and getattr(act, "dynamic", None) is True
        and getattr(act, "strategy", None) == "token"
    )


def install_ipc_agrs() -> None:
    """Bind IPC dispatch and reduction to each AgRsAll2AllManager."""
    if os.environ.get("VLLM_HCU_IPC_AGRS", "1") == "0":
        return
    lib = _load_ipc_agrs_lib()
    if lib is None:
        return

    from vllm.config import get_current_vllm_config_or_none
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    if getattr(AgRsAll2AllManager.dispatch, "_hcu_ipc_agrs", False):
        return

    orig_init = AgRsAll2AllManager.__init__
    orig_dispatch = AgRsAll2AllManager.dispatch
    orig_dispatch_router = AgRsAll2AllManager.dispatch_router_logits
    orig_combine = AgRsAll2AllManager.combine
    orig_combine_into = AgRsAll2AllManager.combine_into_output
    orig_destroy = AgRsAll2AllManager.destroy

    @functools.wraps(orig_init)
    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        # Core sets the model context during construction, not every forward.
        self._hcu_ipc_int8 = self.use_ep and _can_dispatch_int8(
            get_current_vllm_config_or_none()
        )

    @functools.wraps(orig_dispatch_router)
    def patched_dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ):
        dist_group = self._get_comm_group(is_sequence_parallel)
        comm = _get_or_init_comm(self, dist_group, hidden_states.device, lib)
        if comm is not None:
            sizes = _norm_sizes(self._get_sizes(hidden_states.shape[0], dist_group))
            tensors = [hidden_states, router_logits]
            if extra_tensors is not None:
                tensors.extend(extra_tensors)
            if comm.can_all_gather(tensors, sizes):
                gathered = comm.all_gatherv(tensors, sizes)
                if extra_tensors is not None:
                    return gathered[0], gathered[1], gathered[2:]
                return gathered[0], gathered[1]
        return orig_dispatch_router(
            self, hidden_states, router_logits, is_sequence_parallel, extra_tensors
        )

    @functools.wraps(orig_dispatch)
    def patched_dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ):
        dist_group = self._get_comm_group(is_sequence_parallel)
        comm = _get_or_init_comm(self, dist_group, hidden_states.device, lib)
        if comm is not None:
            sizes = _norm_sizes(self._get_sizes(hidden_states.shape[0], dist_group))
            total = sizes[0] + sizes[1]
            # Pre-AllGather INT8 MoE Transport: quantize local [M_local, 2048]
            # once before HSW IPC AG, halving HSW bytes and per_token_quant work!
            if (
                extra_tensors is None
                and getattr(self, "_hcu_ipc_int8", False)
                and os.environ.get("VLLM_HCU_IPC_INT8_DISPATCH", "1") != "0"
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.ndim == 2
                and hidden_states.shape[1] == 2048
                and 0 < total <= 256
                and max(sizes[0], sizes[1]) * 2304 <= comm.region_bytes
                and (_row_bytes(topk_weights) & 3) == 0
                and (_row_bytes(topk_ids) & 3) == 0
            ):
                g_hq, g_hs, g_w, g_ids = comm.quant_all_gatherv(
                    hidden_states, topk_weights, topk_ids, sizes
                )
                # Shape/dtype carrier only. ASM consumes the pair directly,
                # and the Triton fallback reconstructs BF16 from the same pair.
                carrier = torch.empty(
                    (total, 2048),
                    dtype=torch.bfloat16,
                    device=hidden_states.device,
                )
                carrier._hcu_prequant = (g_hq, g_hs)
                carrier._hcu_ipc_sizes = sizes
                return carrier, g_w, g_ids

            tensors = [hidden_states, topk_weights, topk_ids]
            if extra_tensors is not None:
                tensors.extend(extra_tensors)
            if comm.can_all_gather(tensors, sizes):
                gathered = comm.all_gatherv(tensors, sizes)
                if (
                    hidden_states.dtype == torch.bfloat16
                    and hidden_states.ndim == 2
                    and hidden_states.shape[1] == 2048
                ):
                    gathered[0]._hcu_ipc_sizes = sizes
                if extra_tensors is None:
                    return gathered[0], gathered[1], gathered[2]
                return gathered[0], gathered[1], gathered[2], gathered[3:]
        return orig_dispatch(
            self, hidden_states, topk_weights, topk_ids, is_sequence_parallel, extra_tensors
        )

    @functools.wraps(orig_combine)
    def patched_combine(
        self,
        hidden_states: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        dist_group = self._get_comm_group(is_sequence_parallel)
        comm = _get_or_init_comm(self, dist_group, hidden_states.device, lib)
        if comm is not None:
            sizes = _norm_sizes(
                self._get_sizes(hidden_states.shape[0] // dist_group.world_size, dist_group)
            )
            if comm.can_reduce_scatter(hidden_states, sizes):
                out = torch.empty(
                    (sizes[comm.rank], hidden_states.shape[1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                deferred = getattr(hidden_states, "_hcu_deferred_moe_sum", None)
                if deferred is not None:
                    hidden_states._hcu_deferred_moe_sum = None
                    second, topk_ids, expert_map, global_num_experts = deferred
                    return comm.masked_moe_sum_reduce_scatterv_into(
                        second, topk_ids, expert_map, global_num_experts, out, sizes
                    )
                return comm.reduce_scatterv_into(hidden_states, out, sizes)
        return orig_combine(self, hidden_states, is_sequence_parallel)

    @functools.wraps(orig_combine_into)
    def patched_combine_into_output(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        dist_group = self._get_comm_group(is_sequence_parallel)
        comm = _get_or_init_comm(self, dist_group, hidden_states.device, lib)
        if comm is not None:
            sizes = _norm_sizes(
                self._get_sizes(hidden_states.shape[0] // dist_group.world_size, dist_group)
            )
            if (
                output.is_contiguous()
                and output.dtype == torch.bfloat16
                and comm.can_reduce_scatter(hidden_states, sizes)
            ):
                deferred = getattr(hidden_states, "_hcu_deferred_moe_sum", None)
                if deferred is not None:
                    hidden_states._hcu_deferred_moe_sum = None
                    second, topk_ids, expert_map, global_num_experts = deferred
                    return comm.masked_moe_sum_reduce_scatterv_into(
                        second, topk_ids, expert_map, global_num_experts, output, sizes
                    )
                return comm.reduce_scatterv_into(hidden_states, output, sizes)
        return orig_combine_into(self, hidden_states, output, is_sequence_parallel)

    @functools.wraps(orig_destroy)
    def patched_destroy(self):
        comms = getattr(self, "_hcu_ipc_comms", None)
        if comms:
            for comm in comms.values():
                if comm is not None:
                    comm.close()
            comms.clear()
        return orig_destroy(self)

    patched_dispatch._hcu_ipc_agrs = True
    AgRsAll2AllManager.__init__ = patched_init
    AgRsAll2AllManager.dispatch_router_logits = patched_dispatch_router_logits
    AgRsAll2AllManager.dispatch = patched_dispatch
    AgRsAll2AllManager.combine = patched_combine
    AgRsAll2AllManager.combine_into_output = patched_combine_into_output
    AgRsAll2AllManager.destroy = patched_destroy
    logger.info("Qwen4 patched AgRsAll2AllManager -> pure-HIP 2-GPU HSW IPC AG+RS")
