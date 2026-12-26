# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contract and rsibox hot-swap tests for TRA-176b unified Triton page copy."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import runpy
import sys
import types
from unittest.mock import patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    REPO_ROOT / "adapter_extension" / "src" / "hcu_vllm_das" / "dsa_cache_layer_split.py"
)
REAL_WIDTHS = (19008, 2304, 37440, 4608)


class _FakeTritonCompiledKernel:
    """CPU simulator matching _copy_pages_u64_kernel's exact int64 row copy semantics."""

    function = None
    packed_metadata = None

    def launch_metadata(self, grid, stream, *args):
        return None

    def run(self, grid_0, grid_1, grid_2, stream, function, packed_metadata,
            launch_metadata, enter_hook, exit_hook, *args, **kwargs):
        (
            src_ptr,
            dst_ptr,
            ids_ptr,
            num_rows,
            cols_i64,
            src_row_stride_i64,
            dst_row_stride_i64,
            src_indexed,
            dst_indexed,
        ) = args[:9]
        ids_t = ids_ptr._inner if isinstance(ids_ptr, _FakeCudaTensorProxy) else ids_ptr
        assert isinstance(src_ptr, torch.Tensor) and src_ptr.dtype == torch.int64
        assert isinstance(dst_ptr, torch.Tensor) and dst_ptr.dtype == torch.int64
        assert isinstance(ids_t, torch.Tensor) and ids_t.dtype in (torch.int32, torch.int64)
        assert src_ptr.stride(0) == src_row_stride_i64 and src_ptr.stride(1) == 1
        assert dst_ptr.stride(0) == dst_row_stride_i64 and dst_ptr.stride(1) == 1
        assert grid_0 == num_rows
        assert grid_1 == (cols_i64 + 511) // 512
        for row_idx in range(num_rows):
            src_row = int(ids_t[row_idx].item()) if src_indexed != 0 else row_idx
            dst_row = int(ids_t[row_idx].item()) if dst_indexed != 0 else row_idx
            dst_ptr[dst_row, :cols_i64].copy_(src_ptr[src_row, :cols_i64])


class _FakeCudaModule:
    """Wrap torch module only for runtime.torch inside _broadcast_pages."""

    def __init__(self, real_torch):
        self._real = real_torch
        self.current = 1
        self.cuda = types.SimpleNamespace(device=self._switch_device)

    @contextmanager
    def _switch_device(self, device):
        previous, self.current = self.current, device.index
        try:
            yield
        finally:
            self.current = previous

    def __getattr__(self, name):
        return getattr(self._real, name)

    def empty(self, *args, **kwargs):
        kwargs.pop("device", None)
        t = self._real.empty(*args, **kwargs)
        return _FakeCudaTensorProxy(t)


class _FakeCudaTensorProxy:
    """Minimal proxy over a real CPU tensor presenting is_cuda=True for guard tests."""

    def __init__(self, inner: torch.Tensor):
        self._inner = inner

    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return types.SimpleNamespace(type="cuda", index=0)

    def set_(self, storage, offset, size, stride):
        self._inner.set_(storage, offset, size, stride)

    def view(self, dtype):
        return self._inner.view(dtype)

    def storage_offset(self):
        return self._inner.storage_offset()

    def data_ptr(self):
        return self._inner.data_ptr()

    def index_copy_(self, dim, index, source):
        idx = index._inner if isinstance(index, _FakeCudaTensorProxy) else index
        src = source._inner if isinstance(source, _FakeCudaTensorProxy) else source
        assert idx.dtype != torch.int32
        return self._inner.index_copy_(dim, idx, src)

    def __getitem__(self, item):
        res = self._inner[item]
        return _FakeCudaTensorProxy(res) if isinstance(res, torch.Tensor) else res

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _load_candidate():
    spec = importlib.util.spec_from_file_location("hcu_vllm_das._tra176b_candidate", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


runtime = _load_candidate()
swap_helpers = runpy.run_path(str(Path(__file__).with_name("test_tra176b_swap_cpu.py")))


@pytest.fixture
def accelerated(monkeypatch):
    from vllm import triton_utils

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    compiled = _FakeTritonCompiledKernel()
    if importlib.util.find_spec("triton") is None:
        def launch(grid, *args, **kwargs):
            compiled.run(*grid, 1, None, None, None, None, None, None, *args, **kwargs)

        triton = types.SimpleNamespace(jit=lambda fn: swap_helpers["SimulatedJit"](fn, launch))
        language = types.SimpleNamespace(constexpr=int)
    else:
        import triton
        import triton.language as language

    with patch.multiple(triton_utils, HAS_TRITON=True, triton=triton, tl=language):
        yield _load_candidate()


@contextmanager
def _cpu_triton_harness(kernel_fn):
    if isinstance(kernel_fn, swap_helpers["SimulatedJit"]):
        yield
        return
    import triton
    from triton.backends.compiler import GPUTarget

    driver = types.SimpleNamespace(
        get_current_device=lambda: 0,
        get_current_stream=lambda _dev: 0,
        get_current_target=lambda: GPUTarget("hip", "gfx938", 64),
    )
    with patch.object(triton.runtime.driver, "_active", driver), \
         patch.object(kernel_fn, "_do_compile", return_value=_FakeTritonCompiledKernel()), \
         patch.object(kernel_fn, "function", None, create=True):
        yield


def test_ast_single_kernel_and_no_nested_closures():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    bcast_nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_broadcast_pages"
    ]
    assert len(bcast_nodes) == 1
    nested = [
        type(child).__name__
        for child in ast.walk(bcast_nodes[0])
        if child is not bcast_nodes[0]
        and isinstance(
            child,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Lambda,
                ast.GeneratorExp,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
            ),
        )
    ]
    assert nested == []

    kernel_nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_copy_pages_u64_kernel"
    ]
    assert len(kernel_nodes) == 1
    assert any(
        isinstance(d, ast.Attribute) and d.attr == "jit"
        for d in kernel_nodes[0].decorator_list
    )


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_cpu_tensors_fall_back_without_cuda_init(ids_dtype):
    num_blocks, page_bytes, byte_stride = 6, 128, 192
    total_bytes = num_blocks * byte_stride + 4096
    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    owner_cache = owner_buf[:num_blocks * byte_stride].as_strided((num_blocks, page_bytes), (byte_stride, 1))
    peer_cache = peer_buf[:num_blocks * byte_stride].as_strided((num_blocks, page_bytes), (byte_stride, 1))
    owner_cache[1].fill_(37)
    owner_cache[4].fill_(91)
    peer_cache[0].fill_(255)
    peer_cache[2].fill_(177)

    ids = torch.tensor([1, 4], dtype=ids_dtype)
    wire_offset = num_blocks * byte_stride + 256
    wire_box = {}

    def owner_bcast(wire, src):
        wire_box["data"] = wire.clone()

    def peer_bcast(wire, src):
        wire.copy_(wire_box["data"])

    with patch.object(runtime, "_copy_pages_u64_kernel", None):
        runtime._broadcast_pages(
            owner_cache, types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast),
            0, ids, num_blocks, 0, byte_stride, page_bytes, wire_offset, 1024,
        )
        runtime._broadcast_pages(
            peer_cache, types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast),
            0, ids, num_blocks, 0, byte_stride, page_bytes, wire_offset, 1024,
        )
    assert torch.equal(peer_cache[1], owner_cache[1])
    assert torch.equal(peer_cache[4], owner_cache[4])
    assert torch.all(peer_cache[0] == 255)
    assert torch.all(peer_cache[2] == 177)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("width", REAL_WIDTHS)
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("whole_page", [False, True])
def test_triton_gather_and_scatter_parity_real_widths(width, ids_dtype, whole_page, accelerated):
    runtime = accelerated
    num_blocks = 12
    byte_stride = 114048 if width == 19008 else 63360
    byte_offset = 64
    wire_offset = byte_offset + num_blocks * byte_stride + 256
    capacity = width * 4 if whole_page else 4608
    total_bytes = wire_offset + capacity + 256

    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    owner_pages = torch.empty(0, dtype=torch.uint8)
    owner_pages.set_(owner_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))
    peer_pages = torch.empty(0, dtype=torch.uint8)
    peer_pages.set_(peer_buf.untyped_storage(), byte_offset, (num_blocks, width), (byte_stride, 1))

    # Populate distinct deterministic pattern on selected and unselected rows.
    gen = torch.Generator().manual_seed(176 + width)
    pattern = torch.randint(0, 256, (num_blocks, width), dtype=torch.uint8, generator=gen)
    owner_pages.copy_(pattern)
    peer_pages.fill_(203)
    peer_buf[:byte_offset] = 77
    for b in range(num_blocks):
        s = byte_offset + b * byte_stride + width
        peer_buf[s:byte_offset + (b + 1) * byte_stride] = 88

    selected = [1, 3, 7, 10]
    ids_cpu = torch.tensor(selected, dtype=ids_dtype)
    ids_proxy = _FakeCudaTensorProxy(ids_cpu)
    owner_proxy = _FakeCudaTensorProxy(owner_pages)
    peer_proxy = _FakeCudaTensorProxy(peer_pages)

    launch_calls = []
    orig_getitem = type(runtime._copy_pages_u64_kernel).__getitem__

    def tracked_getitem(self, grid):
        runner = orig_getitem(self, grid)
        def wrapped(*args, **kwargs):
            assert runtime.torch.current == 0
            assert args[2].dtype == ids_dtype
            launch_calls.append((grid, args[7], args[8], args[4]))
            return runner(*args, **kwargs)
        return wrapped

    wire_queue = []
    def owner_bcast(wire, src):
        wire_queue.append(wire._inner.clone() if isinstance(wire, _FakeCudaTensorProxy) else wire.clone())

    def peer_bcast(wire, src):
        dst = wire._inner if isinstance(wire, _FakeCudaTensorProxy) else wire
        dst.copy_(wire_queue.pop(0))

    with _cpu_triton_harness(runtime._copy_pages_u64_kernel):
        with patch.object(type(runtime._copy_pages_u64_kernel), "__getitem__", tracked_getitem), \
             patch.object(runtime, "torch", _FakeCudaModule(torch)):
            runtime._broadcast_pages(
                owner_proxy, types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast),
                0, ids_proxy, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity,
            )
            runtime._broadcast_pages(
                peer_proxy, types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast),
                0, ids_proxy, num_blocks, byte_offset, byte_stride, width, wire_offset, capacity,
            )
            assert runtime.torch.current == 1

    assert launch_calls and not wire_queue
    assert any(c[1] == 1 and c[2] == 0 for c in launch_calls)
    assert any(c[1] == 0 and c[2] == 1 for c in launch_calls)
    for b in range(num_blocks):
        if b in selected:
            assert torch.equal(peer_pages[b], owner_pages[b])
        else:
            assert torch.all(peer_pages[b] == 203)
    assert torch.all(peer_buf[:byte_offset] == 77)
    for b in range(num_blocks):
        s = byte_offset + b * byte_stride + width
        assert torch.all(peer_buf[s:byte_offset + (b + 1) * byte_stride] == 88)


@pytest.mark.parametrize(
    "case_name,byte_offset,byte_stride,page_bytes,wire_offset,capacity,contig_ids",
    [
        ("width_not_div8", 64, 128, 100, 1024, 512, True),
        ("stride_not_div8", 64, 132, 128, 1024, 512, True),
        ("region_offset_not_div8", 68, 128, 128, 1024, 512, True),
        ("wire_offset_not_div8", 64, 128, 128, 1028, 512, True),
        ("column_not_div8", 64, 128, 52, 1024, 28, True),
        ("ids_non_contiguous", 64, 128, 128, 1024, 512, False),
        ("mixed_tail", 64, 128, 100, 1024, 96, True),
        ("no_triton", 64, 128, 128, 1024, 512, True),
        ("master_unset", 64, 128, 128, 1024, 512, True),
        ("master_off", 64, 128, 128, 1024, 512, True),
    ],
)
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_alignment_stride_and_dtype_guards_fall_back_safely(
    case_name, byte_offset, byte_stride, page_bytes, wire_offset, capacity, ids_dtype, contig_ids,
    accelerated, monkeypatch,
):
    runtime = accelerated
    runtime.HAS_TRITON = case_name != "no_triton"
    if case_name == "master_unset":
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    elif case_name == "master_off":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    num_blocks = 5
    total_bytes = wire_offset + capacity + 512
    owner_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    peer_buf = torch.zeros(total_bytes, dtype=torch.uint8)
    owner_pages = torch.empty(0, dtype=torch.uint8)
    owner_pages.set_(owner_buf.untyped_storage(), byte_offset, (num_blocks, page_bytes), (byte_stride, 1))
    peer_pages = torch.empty(0, dtype=torch.uint8)
    peer_pages.set_(peer_buf.untyped_storage(), byte_offset, (num_blocks, page_bytes), (byte_stride, 1))

    owner_pages[1].fill_(55)
    owner_pages[3].fill_(66)
    peer_pages.fill_(9)

    ids_base = torch.tensor([1, 4, 3, 4], dtype=ids_dtype)
    ids_cpu = torch.tensor([1, 3], dtype=ids_dtype) if contig_ids else ids_base[::2]
    ids_proxy = _FakeCudaTensorProxy(ids_cpu)

    owner_proxy = _FakeCudaTensorProxy(owner_pages)
    peer_proxy = _FakeCudaTensorProxy(peer_pages)

    triton_calls = []
    orig_getitem = type(runtime._copy_pages_u64_kernel).__getitem__

    def tracked_getitem(self, grid):
        runner = orig_getitem(self, grid)
        def wrapped(*args, **kwargs):
            triton_calls.append(args[4])
            return runner(*args, **kwargs)
        return wrapped

    wire_queue = []
    def owner_bcast(wire, src):
        wire_queue.append(wire._inner.clone() if isinstance(wire, _FakeCudaTensorProxy) else wire.clone())

    def peer_bcast(wire, src):
        dst = wire._inner if isinstance(wire, _FakeCudaTensorProxy) else wire
        dst.copy_(wire_queue.pop(0))

    real_select = torch.index_select
    torch_calls = []

    def patched_select(inp, dim, idx, *, out=None):
        torch_calls.append(dim)
        inp_r = inp._inner if isinstance(inp, _FakeCudaTensorProxy) else inp
        idx_r = idx._inner if isinstance(idx, _FakeCudaTensorProxy) else idx
        out_r = out._inner if isinstance(out, _FakeCudaTensorProxy) else out
        assert idx_r.dtype == torch.int64
        return real_select(inp_r, dim, idx_r, out=out_r)

    fake_torch = _FakeCudaModule(torch)
    fake_torch.index_select = patched_select

    with _cpu_triton_harness(runtime._copy_pages_u64_kernel):
        with patch.object(type(runtime._copy_pages_u64_kernel), "__getitem__", tracked_getitem), \
             patch.object(runtime, "torch", fake_torch):
            runtime._broadcast_pages(
                owner_proxy, types.SimpleNamespace(rank_in_group=0, broadcast=owner_bcast),
                0, ids_proxy,
                num_blocks, byte_offset, byte_stride, page_bytes, wire_offset, capacity,
            )
            runtime._broadcast_pages(
                peer_proxy, types.SimpleNamespace(rank_in_group=1, broadcast=peer_bcast),
                0, ids_proxy,
                num_blocks, byte_offset, byte_stride, page_bytes, wire_offset, capacity,
            )

    assert not wire_queue
    expected = [12] * 4 if case_name == "mixed_tail" else []
    assert triton_calls == expected, case_name
    if case_name in ("master_unset", "master_off"):
        assert torch_calls == [0]
    assert torch.all(peer_pages[1] == 55)
    assert torch.all(peer_pages[3] == 66)
    assert torch.all(peer_pages[[0, 2, 4]] == 9)


@pytest.mark.parametrize("rank", [0, 1])
def test_unsupported_ids_dtype_reaches_torch_error(accelerated, rank):
    backing = torch.zeros(1536, dtype=torch.uint8)
    pages = _FakeCudaTensorProxy(backing[64:576].view(4, 128))
    ids = _FakeCudaTensorProxy(torch.tensor([1, 2], dtype=torch.int16))
    pcp = types.SimpleNamespace(rank_in_group=rank, broadcast=lambda wire, src: None)
    fake_torch = _FakeCudaModule(torch)

    def select(region, dim, index, *, out):
        return torch.index_select(region._inner, dim, index._inner, out=out._inner)

    fake_torch.index_select = select
    with patch.object(accelerated, "_copy_pages_u64_kernel", None), \
         patch.object(accelerated, "torch", fake_torch), \
         pytest.raises((RuntimeError, IndexError), match="(?i)index|dtype"):
        accelerated._broadcast_pages(pages, pcp, 0, ids, 4, 64, 128, 128, 1024, 512)
    assert torch.count_nonzero(backing) == 0


@pytest.mark.parametrize("scalar_type", ["i32", "i64"])
def test_triton_compiles_gfx938_with_int64_indexing(accelerated, scalar_type):
    runtime = accelerated
    triton = pytest.importorskip("triton", reason="gfx938 offline compiler required")
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("hip", "gfx938", 64)
    for ids_ty in ("*i64", "*i32"):
        src = triton.compiler.ASTSource(
            fn=runtime._copy_pages_u64_kernel,
            signature={
                "src_ptr": "*i64",
                "dst_ptr": "*i64",
                "ids_ptr": ids_ty,
                "num_rows": "i32",
                "cols_i64": scalar_type,
                "src_row_stride_i64": scalar_type,
                "dst_row_stride_i64": scalar_type,
                "src_indexed": "i32",
                "dst_indexed": "i32",
                "BLOCK_COLS": "constexpr",
            },
            constexprs={"BLOCK_COLS": 512},
        )
        compiled = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1})
        assert "hsaco" in compiled.asm
        ttir = compiled.asm["ttir"]
        assert "arith.muli" in ttir and ": i64" in ttir
        # Verify >2GiB stride arithmetic stays 64-bit in TTIR.
        assert "!tt.ptr<i64>, i64" in ttir


def test_rsibox_swap_lifecycle_and_zero_uneven_witness(tmp_path, accelerated):
    def exercise(module, rank):
        backing = torch.zeros(1024, dtype=torch.uint8)
        pages = _FakeCudaTensorProxy(backing[:256].view(4, 64))
        ids = _FakeCudaTensorProxy(torch.tensor([1, 2], dtype=torch.int64))
        pcp = types.SimpleNamespace(rank_in_group=rank, broadcast=lambda wire, src: None)
        with _cpu_triton_harness(module._copy_pages_u64_kernel), \
             patch.object(module, "torch", _FakeCudaModule(torch)):
            for owner in (0, 4):
                module._broadcast_pages(pages, pcp, owner, ids, 4, 0, 64, 64, 512, 512)

    swap_helpers["check_swap"](tmp_path, exercise)
