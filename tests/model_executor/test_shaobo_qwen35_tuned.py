# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in, layout, plan lifetime and per-model isolation contracts."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.model_executor.layers.shaobo_qwen35 import scope, tuned
from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import config


@pytest.fixture
def target(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_FP8", "1")
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_TUNED", "1")
    monkeypatch.setattr(
        tuned, "version", lambda _: "0.28.1+dtk2704.torch2130.2612021820.gb95ba2"
    )
    text = NS(
        intermediate_size=17408,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_value_heads=48,
        linear_num_key_heads=16,
    )
    cfg = NS(model_config=NS(hf_text_config=text))
    props = NS(gcnArchName="gfx946:sramecc+:xnack-", multi_processor_count=96)
    native = Mock()
    monkeypatch.setattr(tuned, "runtime", native, raising=False)
    return cfg, props, native


@pytest.mark.parametrize(
    "name,value",
    [
        ("gcnArchName", "gfx938"),
        ("gcnArchName", "gfx9460"),
        ("multi_processor_count", 48),
        ("intermediate_size", 5120),
        ("head_dim", 128),
        ("num_key_value_heads", 8),
        ("linear_num_value_heads", 32),
        ("linear_num_key_heads", 8),
    ],
)
def test_incompatible_target_never_loads_native(target, name, value):
    cfg, props, native = target
    setattr(
        props if hasattr(props, name) else cfg.model_config.hf_text_config, name, value
    )
    assert tuned.load_for_runner(cfg, props, "7.2.26492") is None
    native.load_libraries.assert_not_called()


@pytest.mark.parametrize(
    "flag", ["VLLM_HCU_SHAOBO_QWEN35_FP8", "VLLM_HCU_SHAOBO_QWEN35_TUNED"]
)
def test_missing_flags_do_not_load_native(monkeypatch, target, flag):
    cfg, props, native = target
    monkeypatch.delenv(flag)
    assert tuned.load_for_runner(cfg, props, "7.2.26492") is None
    native.load_libraries.assert_not_called()


def test_library_and_version_guards(target, monkeypatch):
    cfg, props, native = target
    assert tuned.load_for_runner(cfg, props, "7.2.26492") is native
    native.load_libraries.side_effect = OSError("grid.so unavailable")
    assert tuned.load_for_runner(cfg, props, "7.2.26492") is None
    assert tuned.load_for_runner(cfg, props, "7.1") is None
    monkeypatch.setattr(tuned, "version", lambda _: "0.33")
    assert tuned.load_for_runner(cfg, props, "7.2.26492") is None
    assert native.load_libraries.call_count == 2


def test_shared_hooks_do_not_leak_across_devices_threads_or_failures():
    left, right = NS(device="cuda:0"), NS(device="cuda:1")

    def body():
        assert scope.active(left) and not scope.active(right)
        assert scope.scoped(lambda: scope.active(right), right.device)()
        assert scope.active(left)
        with ThreadPoolExecutor(1) as pool:
            assert not pool.submit(scope.active, left).result()
        raise ValueError("layer failure")

    assert not scope.active(left)
    with pytest.raises(ValueError, match="layer failure"):
        scope.scoped(body, left.device)()
    assert not scope.active(left)


def test_tables():
    for (m, n, k), stripes in config.MM.items():
        assert sum(width for width, _ in stripes) == n
        assert all(width > 0 and index > 0 for width, index in stripes)
    assert set(config.GRID3) == {32, 64}
    assert set(config.Q4) == {1, 2, 4, 8, 16, 32, 64}
    for m, (bm, bn, bk, split, _, _) in config.BA.items():
        assert 5120 % (bk * split) == 0 and 96 % bn == 0
        assert m <= bm or m % bm == 0
    for _, tile, _, _, parts in (*config.SEG.values(), *config.ODD.values()):
        assert 128 % tile == 0 and parts > 0 and parts & (parts - 1) == 0


def test_cold_graph_and_rejected_second_stripe_never_write(monkeypatch):
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import runtime

    engine = Mock()
    monkeypatch.setattr(runtime, "load_libraries", lambda: (engine, None))
    monkeypatch.setattr(runtime.tls, "cache", {}, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: NS(cuda_stream=42))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = NS(shape=(4096, 6144), device=NS(index=0))
    w = NS(size=lambda _: 5120)
    assert runtime.matmul(x, w) is None
    engine.make_plan.assert_not_called()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    engine.make_plan.side_effect = [1, None]
    assert runtime.matmul(x, w) is None
    assert runtime.matmul(x, w) is None
    assert engine.make_plan.call_count == 2
    engine.q27_run.assert_not_called()
    runtime.tls.cache.clear()
    engine.free_plan.assert_called_once_with(1)


def test_proxy_keeps_other_models_on_original_launch(monkeypatch):
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import segment
    from vllm_hcu.patch.worker.op_opt.patch_triton_unified_attention import (
        _SingleStageKernelProxy,
    )

    launch = Mock()
    chosen = Mock(return_value=True)
    monkeypatch.setattr(segment, "try_launch", chosen)

    class Kernel:
        def __getitem__(self, grid):
            return launch

    proxy = _SingleStageKernelProxy(Kernel())[(16, 4)]
    tensor = NS(device="cuda:0")

    def run():
        return proxy(query_ptr=tensor, num_stages=2)

    assert run() is launch.return_value
    assert scope.scoped(run, "cuda:1")() is launch.return_value
    chosen.assert_not_called()
    assert scope.scoped(run, "cuda:0")() is None
    chosen.assert_called_once()
    assert run() is launch.return_value
    assert launch.call_count == 3
    launch.assert_called_with(query_ptr=tensor, num_stages=1)


def test_segmented_attention_requires_exact_layout_and_scales(monkeypatch):
    from vllm.v1.kv_cache_interface import KVQuantMode

    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import segment

    launch = Mock()
    monkeypatch.setattr(segment, "launch", launch)

    def meta(*shape, dtype=torch.float32):
        return torch.empty(*shape, device="meta", dtype=dtype)

    q = NS(
        is_cuda=True,
        device=torch.device("meta"),
        shape=(4, 24, 256),
        dtype=torch.bfloat16,
        is_contiguous=lambda: True,
    )
    kv = meta(32, 4, 128, 256, dtype=torch.float8_e4m3fn).transpose(1, 2)
    args = {
        "query_ptr": q,
        "output_ptr": q,
        "key_cache_ptr": kv,
        "value_cache_ptr": kv,
        "block_tables_ptr": meta(1, 32, dtype=torch.int32),
        "seq_lens_ptr": meta(1, dtype=torch.int32),
        "query_start_len_ptr": meta(2, dtype=torch.int32),
        "k_scale": meta(1),
        "v_scale": meta(1),
        "num_seqs": 1,
        "IS_3D": False,
        "USE_CAUSAL": True,
        "HEAD_SIZE": 256,
        "BLOCK_SIZE": 128,
        "num_query_heads": 24,
        "num_queries_per_kv": 6,
        "scale": 0.0625,
        "KV_QUANT_MODE": KVQuantMode.FP8_PER_TENSOR,
    }
    for bad in [
        {"IS_3D": True},
        {"USE_SINKS": True},
        {"USE_CAUSAL": False},
        {"scale": 0.125},
        {"k_scale": meta(4)},
        {"k_scale": 1.0},
        {"value_cache_ptr": kv.contiguous()},
    ]:
        assert not segment.try_launch((1, 4), {**args, **bad})
    launch.assert_not_called()
    assert segment.try_launch((1, 4), args)
    assert launch.call_args.args[-1] == config.SEG["q4b1"]


@pytest.mark.parametrize("part", ["h", "o"])
@pytest.mark.parametrize(
    "mode", ["missing", "oserror", "bad_signature", "valid", "launch_error"]
)
def test_optional_chunk_dispatch(monkeypatch, request, part, mode):
    import inspect
    import sys
    from types import ModuleType

    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import chunk
    from vllm_hcu.patch.worker.op_opt import patch_fla_chunk_delta_h as chunk_h
    from vllm_hcu.patch.worker.op_opt import patch_fla_chunk_o as chunk_o

    # Keep simulated module changes local to this test.
    chunk._optional_kernel.cache_clear()
    request.addfinalizer(chunk._optional_kernel.cache_clear)

    def original_h(
        k,
        w,
        u,
        g=None,
        gk=None,
        initial_state=None,
        output_final_state=False,
        chunk_size=64,
        save_new_value=True,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        use_exp2=False,
    ):
        pytest.fail("the HIP provider is available")

    def original_o(
        q,
        k,
        v,
        h,
        g=None,
        scale=None,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=64,
        core_attn_out=None,
    ):
        pytest.fail("the HIP provider is available")

    adapter = chunk_h if part == "h" else chunk_o
    module = ModuleType(adapter.TARGET_MODULE)
    module.FLA_CHUNK_SIZE = 64
    module.chunk_gated_delta_rule_fwd_h = original_h
    module.chunk_fwd_o = original_o
    hip = Mock()
    monkeypatch.setattr(
        adapter, "make_provider_selector", lambda *args: lambda: (adapter.AITER, hip)
    )
    adapter.apply_to_module(module)

    path = "aiter.ops.triton.fla.vllm." + (
        "chunk_delta_h" if part == "h" else "chunk_o"
    )
    symbol = (
        "launch_chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
        if part == "h"
        else "chunk_fwd_o"
    )
    optional = ModuleType(path)
    launch = Mock()
    if mode == "oserror":

        def broken(name):
            raise OSError("optional shared object unavailable")

        optional.__getattr__ = broken
    elif mode != "missing":
        # Match the gfx946 entry points, including the keyword-only H launcher.
        args = (
            "k u w v_new g gk h initial_state initial_state_indices final_state "
            "cu_seqlens chunk_offsets N T H Hg K V BT use_exp2 transpose_state_layout"
            if part == "h"
            else "q k v h g g_gamma scale cu_seqlens chunk_size chunk_indices "
            "use_exp2 transpose_state_layout"
        )
        if mode != "bad_signature":
            args += " kernel_cfg"
        launch.__signature__ = inspect.Signature(
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY)
            for name in args.split()
        )
        setattr(optional, symbol, launch)
        if mode == "launch_error":
            launch.side_effect = RuntimeError("device error")
    monkeypatch.setitem(sys.modules, path, optional)

    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="meta", dtype=dtype)

    k = meta(1, 4096, 16, 128)
    v = meta(1, 4096, 48, 128)
    g = meta(1, 4096, 48, dtype=torch.float32)
    state = meta(1, 48, 128, 128, dtype=torch.float32)
    cu = meta(2, dtype=torch.int32)
    indices = meta(64, 2, dtype=torch.int32)
    offsets = meta(2, dtype=torch.int64)
    h = meta(1, 64, 48, 128, 128)
    if part == "h":

        def invoke():
            return module.chunk_gated_delta_rule_fwd_h(
                k, v, v, g, None, state, True, 64, True, cu, indices, offsets, False
            )
    else:

        def invoke():
            return module.chunk_fwd_o(k, k, v, h, g, 0.25, cu, indices)

    assert invoke() is hip.return_value
    hip.reset_mock()
    call = scope.scoped(invoke, k.device)
    if mode == "launch_error":
        with pytest.raises(RuntimeError, match="device error"):
            call()
        hip.assert_not_called()
    elif mode == "valid":
        call()
        launch.assert_called_once()
        launch.__signature__.bind(**launch.call_args.kwargs)
        assert launch.call_args.kwargs["kernel_cfg"]
        hip.assert_not_called()
    else:
        assert call() is hip.return_value
        hip.assert_called_once()
        if part == "o":
            assert hip.call_args.kwargs["kernel_cfg"] is None
        launch.assert_not_called()
