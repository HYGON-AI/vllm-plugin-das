# SPDX-License-Identifier: Apache-2.0
"""Execute Core construction/forward source with CPU tensor and kernel doubles.

Core source stays in VLLM_TARGET_ROOT (or the installed distribution); none is
vendored here. These are model-routing contracts, not native GPU qualification.
"""
from __future__ import annotations

import __future__
import ast
import copy
import functools
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm import ir

from hcu_vllm_das import gdn_decode
from tests.vllm033 import test_gdn_decode as contracts
from tests.vllm033.gdn_device_utils import CpuKernelTorch


def _source(relative):
    root = os.environ.get("VLLM_TARGET_ROOT")
    if root is None:
        import vllm
        root = Path(vllm.__file__).parent
    root = Path(root)
    path = root / relative
    if not path.is_file():
        path = root / "vllm" / relative
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _load_class(tree, name, namespace, methods=None):
    node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name))
    if methods is not None:
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, "<Core routing contract>", "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


class CudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data)

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def model_runtime(monkeypatch):
    import vllm
    config = SimpleNamespace(custom_ops=["none"], enabled_custom_ops=set(),
                             disabled_custom_ops=set(), static_forward_context={})
    platform = SimpleNamespace(is_rocm=lambda: True, is_cuda_alike=lambda: True,
        is_cpu=lambda: False, is_xpu=lambda: False, is_tpu=lambda: False,
        is_out_of_tree=lambda: False, current_device=lambda: "cpu",
        has_device_capability=lambda _: True, is_arch_support_pdl=lambda: False)
    log = SimpleNamespace(debug=lambda *a: None, warning_once=lambda *a: None,
                          info_once=lambda *a: None)
    # Execute Core's native IR math without its process-global platform selector.
    native_ir = SimpleNamespace(ops=SimpleNamespace(**{
        name: getattr(ir.ops, name).impls["native"].impl_fn
        for name in ("rms_norm", "fused_add_rms_norm")
    }))
    namespace = dict(nn=torch.nn, torch=torch, F=F, ir=native_ir, functools=functools, logger=log,
                     op_registry={}, op_registry_oot={}, current_platform=platform,
                     get_cached_compilation_config=lambda: config)
    custom_tree = _source("model_executor/custom_op.py")
    _load_class(custom_tree, "CustomOp", namespace)
    _load_class(custom_tree, "PluggableLayer", namespace)
    namespace["set_weight_attrs"] = lambda *a: None
    norm = _load_class(_source("model_executor/layers/layernorm.py"), "RMSNormGated", namespace)
    calls = []
    registered = {}
    envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False, VLLM_GDN_DECODE_KERNEL="cuda",
                          VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=False)
    custom_op = ModuleType("vllm.model_executor.custom_op")
    custom_op.__dict__.update(namespace)
    layernorm = ModuleType("vllm.model_executor.layers.layernorm")
    layernorm.RMSNormGated = norm
    utils = ModuleType("vllm.utils.torch_utils")
    utils.direct_register_custom_op = lambda **kw: registered.update({kw["op_name"]: kw["op_func"]})
    compilation = ModuleType("vllm.config.compilation")
    compilation.CompilationMode = SimpleNamespace(NONE=0)
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = platform
    for name, module in (("vllm.envs", envs), ("vllm.model_executor.custom_op", custom_op),
                         ("vllm.platforms", platforms),
                         ("vllm.model_executor.layers.layernorm", layernorm),
                         ("vllm.utils.torch_utils", utils),
                         ("vllm.config.compilation", compilation)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(vllm, "envs", envs)
    path = Path(gdn_decode.__file__).with_name("rms_norm_gated.py")
    spec = importlib.util.spec_from_file_location("hcu_vllm_das._norm_model_contract", path)
    plugin = importlib.util.module_from_spec(spec)
    plugin.__package__ = "hcu_vllm_das"
    monkeypatch.setitem(sys.modules, spec.name, plugin)
    spec.loader.exec_module(plugin)

    def reference(x, z, weight, eps):
        return norm.forward_static(x, z, weight, eps, x.dtype,
                                   group_size=None, norm_before_gate=True, activation="silu")

    def native(x, out, weight, bias, z, residual, rstd, *args):
        assert x.ndim == z.ndim == 2
        assert x.is_contiguous() and z.is_contiguous()
        calls.append(("lightop", tuple(x.shape)))
        out.copy_(reference(x, z, weight, args[5]))

    def fla(x, z, weight, eps, *args, **kwargs):
        calls.append(("fla", tuple(x.shape)))
        return reference(x, z, weight, eps)

    monkeypatch.setattr(plugin, "_lightop_layer_norm_fwd_1pass_opt", lambda: native)
    monkeypatch.setattr(plugin, "torch", CpuKernelTorch(torch))
    monkeypatch.setattr(torch.ops.vllm, "hcu_lightop_qwen_rmsnorm_gated",
                        registered["hcu_lightop_qwen_rmsnorm_gated"], raising=False)
    monkeypatch.setattr(torch.ops.vllm, "fla_rms_norm_gated", fla, raising=False)
    monkeypatch.setattr(plugin, "_vllm_qwen_rmsnorm_gated_fallback", fla)

    class Base(namespace["PluggableLayer"]):
        def __init__(self, cfg, vllm_config, prefix):
            torch.nn.Module.__init__(self)
            self.hidden_size, self.tp_size, self.tp_rank = 32, 1, 0
            self.quant_config, self.prefix = None, prefix
            self.layer_norm_epsilon, self.activation = 1e-6, "silu"
            self.speculative_config = vllm_config.speculative_config
            self.cache_config = vllm_config.cache_config

        def get_state_dtype(self):
            return torch.bfloat16, torch.float32

    class Linear(torch.nn.Module):
        def __init__(self, input_size, output_size, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(output_size, input_size))
            self.bias = None

        def forward(self, x):
            calls.append(("projection", tuple(x.shape)))
            return x, None

    class TorchProxy:
        def __getattr__(self, name):
            return getattr(torch, name)

        def empty(self, shape, **kwargs):
            result = torch.empty(shape, **kwargs)
            return CudaTensor(result) if result.ndim == 3 else result

        def zeros(self, shape, **kwargs):
            result = torch.zeros(shape, **kwargs)
            return CudaTensor(result) if result.ndim == 3 else result

    class Metadata(SimpleNamespace):
        convolve_decodes_separately = False

    cfg = SimpleNamespace(linear_num_key_heads=8, linear_num_value_heads=16,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4)
    vcfg = SimpleNamespace(use_replayssm_trackers=False, speculative_config=None, model_config=SimpleNamespace(dtype=torch.bfloat16),
        cache_config=SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False, use_replayssm=False), compilation_config=config)
    metadata = Metadata(spec_sequence_masks=torch.ones(1, dtype=torch.bool),
        num_decodes=0, num_prefills=0, num_spec_decodes=1, num_actual_tokens=4, num_decode_tokens=0,
        spec_state_indices_tensor=CudaTensor(torch.ones(1, 4, dtype=torch.int32)),
        spec_query_start_loc=CudaTensor(torch.tensor([0, 4], dtype=torch.int32)),
        num_accepted_tokens=CudaTensor(torch.tensor([1], dtype=torch.int32)),
        has_initial_state=None, non_spec_query_start_loc=None, spec_token_indx=None,
        non_spec_token_indx=None, non_spec_state_indices_tensor=None)
    core = ModuleType("_qwen_core_model_contract")
    core.__dict__.update(namespace)
    core.__dict__.update(torch=TorchProxy(), os=os, envs=envs, GatedDeltaNetAttention=Base,
        ColumnParallelLinear=Linear, RowParallelLinear=Linear, GDNAttentionMetadata=Metadata,
        RMSNormGated=norm, divide=lambda a,b: a//b, GDN_AITER_TRITON_AVAILABLE=False, GDN_AITER_FUSED_DECODE_AVAILABLE=False,
        ChunkGatedDeltaRule=lambda: SimpleNamespace(gdn_prefill_backend="triton"),
        sharded_weight_loader=lambda *a: None, mamba_v2_sharded_weight_loader=lambda *a: None,
        get_current_vllm_config=lambda: vcfg, _encode_layer_name=lambda p: p,
        supports_fused_mtp_decode=lambda: True, MAX_FUSED_GDN_MTP_TOKENS=8,
        FUSED_GDN_STATE_DTYPES=(torch.float32, torch.bfloat16), is_conv_state_dim_first=lambda: True,
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"model": metadata}))
    selected = {"__init__", "create_conv_proj", "forward", "forward_hip", "forward_cuda", "_output_projection",
        "_fused_gdn_decode_unsupported_reason", "_can_use_fused_gdn_mtp_decode", "_forward_core",
        "_forward_core_fused_norm", "_forward_core_fused_norm_packed",
        "_forward_core_decode_spec_fused_norm", "_forward_core_decode_spec_post_conv_fused_norm"}
    qwen = _load_class(_source("model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"),
                       "QwenGatedDeltaNetAttention", core.__dict__, selected)
    qwen.maybe_disable_tp = staticmethod(lambda _: False)
    # This CPU harness does not compile the two FlyDSL warm-up kernels.
    qwen._warm_flydsl_prefill = lambda self, state, weights: None

    def projection(size):
        return lambda x: (CudaTensor(torch.randn(x.shape[0], size, dtype=x.dtype)), None)
    qwen.create_qkvz_proj = lambda self, **kw: projection(self.key_dim*2+self.value_dim*2)
    qwen.create_ba_proj = lambda self, **kw: projection(self.num_v_heads*2)
    qwen.split_ba = lambda self, ba: ba.split(self.num_v_heads, dim=-1)

    def unpack(self, value):
        if value is None:
            return None, None, None
        q, k, v = value.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        return (q.reshape(1, -1, self.num_k_heads, self.head_k_dim),
                k.reshape(1, -1, self.num_k_heads, self.head_k_dim),
                v.reshape(1, -1, self.num_v_heads, self.head_v_dim))
    qwen.rearrange_mixed_qkv = unpack
    decode_mode = []

    def attention(*args, **kwargs):
        model = config.static_forward_context[kwargs["layer_name"]]
        if decode_mode:
            return model._forward_core(*args[:4])
        if kwargs.get("use_aiter"):
            args[2].fill_(0.2)
        args[3].fill_(0.5)

    def fused_frontend(mixed, ba, out, **kwargs):
        return config.static_forward_context[kwargs["layer_name"]]._forward_core_fused_norm_packed(mixed, ba, out)

    def conv(x, *args, **kwargs):
        calls.append(("conv", tuple(x.shape)))
        return x

    def fused_kernel(**kwargs):
        calls.append(("core-fused-mtp", tuple(kwargs["out"].shape)))
        kwargs["out"].fill_(0.5)
    core.causal_conv1d_update = conv
    core.fused_mtp_decode_impl = lambda: fused_kernel
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", attention, raising=False)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core_fused_norm_packed", fused_frontend, raising=False)
    _, leaves = contracts._make_fake_core([])
    leaf_names = ("fused_sigmoid_gating_delta_rule_update", "fused_recurrent_gated_delta_rule_packed_decode")

    def tensor_kernel(function, label):
        signature = inspect.signature(function)
        @functools.wraps(function)
        def execute(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            calls.append((label, None))
            return bound.arguments.get("v", bound.arguments.get("out")), bound.arguments["initial_state"]
        return execute

    for op, leaf in gdn_decode._CANONICAL_LEAVES:
        function = tensor_kernel(getattr(leaves[leaf], op), "triton-leaf")
        setattr(core, op, function)
        setattr(leaves[leaf], op, function)
    leaves.update({gdn_decode._TARGET_MODULE: core, gdn_decode._CUSTOM_OP_MODULE: custom_op})
    aiter, boltops = contracts._make_fake_aiter([]), contracts._make_fake_boltops([])
    for module, names, label in (
        (aiter, ("vllm_fused_sigmoid_gating_delta_rule_update", "aiter_fused_recurrent_gated_delta_rule_packed_decode"), "hcu-aiter"),
        (boltops, leaf_names, "hcu-boltops")):
        for name in names:
            setattr(module, name, tensor_kernel(getattr(module, name), label))

    def construct(speculative=False, dtype=torch.bfloat16, interleaved=False):
        config.static_forward_context.clear()
        vcfg.speculative_config = object() if speculative else None
        vcfg.model_config.dtype = dtype
        model = qwen(cfg, vcfg, prefix="model", gqa_interleaved_layout=interleaved)
        model.A_log = torch.nn.Parameter(CudaTensor(model.A_log.detach()), requires_grad=False)
        model.dt_bias = torch.nn.Parameter(CudaTensor(model.dt_bias.detach()), requires_grad=False)
        model.kv_cache = (CudaTensor(torch.zeros(2, model.conv_dim, 3, dtype=torch.bfloat16)),
                          CudaTensor(torch.zeros(2, 16, 128, 128, dtype=torch.float32)))
        return model

    for name in ("_installed", "_plan_state", "_failure"):
        monkeypatch.setattr(gdn_decode, name, None)
    monkeypatch.setattr(gdn_decode, "_installing", False)
    for switch in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "VLLM_GDN_DECODE_KERNEL"):
        monkeypatch.delenv(switch, raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", raising=False)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield SimpleNamespace(config=config, envs=envs, norm=norm, plugin=plugin, core=core,
            custom_op=custom_op, construct=construct, calls=calls, metadata=metadata,
            leaves=leaves, aiter=aiter, boltops=boltops, decode_mode=decode_mode)
    finally:
        torch.set_default_dtype(old_dtype)


@pytest.mark.parametrize("hip_frontend", [False, True])
def test_core_model_forward_norms_three_dimensions_before_flatten(model_runtime, hip_frontend):
    r = model_runtime
    r.core.GDN_AITER_TRITON_AVAILABLE = hip_frontend
    model = r.construct()
    with torch.no_grad():
        output = model(CudaTensor(torch.randn(4, 32)))
    assert output.shape == (4, 2048)
    assert ("lightop", (64, 128)) in r.calls
    assert r.calls[-1] == ("projection", (4, 2048))
    assert not any(name == "fla" for name, _ in r.calls)


@pytest.mark.parametrize("custom_ops", [["all"], ["none"], ["all", "-rms_norm_gated"],
    ["none", "-rms_norm_gated"], ["none", "+rms_norm_gated"]])
@pytest.mark.parametrize("switch", ["default", "master-off", "child-off"])
@pytest.mark.parametrize("layout", ["split-gate", "strided-last", "transposed-x"])
def test_complete_oot_norm_respects_core_negative_directives(model_runtime, monkeypatch, custom_ops, switch, layout):
    r = model_runtime
    r.config.custom_ops = custom_ops
    if switch == "master-off": monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    if switch == "child-off": monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", "0")
    layer = r.norm(128, norm_before_gate=True, activation="silu", dtype=torch.bfloat16)
    x = CudaTensor(torch.randn(4, 16, 128))
    if layout == "split-gate":
        z = CudaTensor(torch.randn(4, 6144)[:, -2048:].reshape(4, 16, 128))
    elif layout == "strided-last":
        z = CudaTensor(torch.randn(4, 16, 256)[..., ::2])
    else:
        x = x.transpose(0, 1)
        z = CudaTensor(torch.randn_like(x))
    x_before, z_before = x.clone(), z.clone()
    expected = layer.forward_native(x, z)
    with torch.no_grad():
        output = layer(x, z)
    torch.testing.assert_close(output, expected)
    assert output.shape == x.shape
    torch.testing.assert_close(x, x_before)
    torch.testing.assert_close(z, z_before)
    native = "-rms_norm_gated" in custom_ops or (custom_ops == ["none"] and switch != "default")
    assert (layer._forward_method.__name__ == "forward_native") == native
    assert [name for name, _ in r.calls] == ([] if native else ["lightop" if switch == "default" else "fla"])


@pytest.mark.parametrize("custom_ops", [["none"], ["none", "+rms_norm_gated"], ["all"]])
@pytest.mark.parametrize("activation,dtype,rows,invariant", [
    ("swish", torch.bfloat16, 4, False),
    ("silu", torch.float16, 4, False),
    ("silu", torch.bfloat16, 4, True),
    ("silu", torch.bfloat16, 37, False),
])
def test_ineligible_gated_norm_keeps_core_dispatch(
    model_runtime, monkeypatch, custom_ops, activation, dtype, rows, invariant,
):
    runtime = model_runtime
    runtime.envs.VLLM_BATCH_INVARIANT = invariant
    inputs = CudaTensor(torch.randn(rows, 128, dtype=dtype))
    gate = CudaTensor(torch.randn_like(inputs))
    for switch in ("0", "1"):
        runtime.config.custom_ops = custom_ops
        monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_QWEN_RMSNORM_GATED", switch)
        layer = runtime.norm(128, norm_before_gate=True, activation=activation, dtype=dtype)
        runtime.config.custom_ops = ["all"] if custom_ops == ["none"] else ["none"]
        runtime.calls.clear()
        with torch.no_grad():
            expected = layer.forward_native(inputs, gate)
            actual = layer(inputs, gate)
        torch.testing.assert_close(actual, expected)
        assert [name for name, _ in runtime.calls] == ([] if custom_ops == ["none"] else ["fla"])


@pytest.mark.parametrize("unbacked", [False, True])
def test_gated_norm_outer_dispatch_does_not_specialize_tokens(
    model_runtime, monkeypatch, unbacked,
):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._dynamo.decorators import mark_unbacked

    runtime = model_runtime
    runtime.config.custom_ops = ["all"]
    monkeypatch.setattr(runtime.plugin, "torch", torch)
    monkeypatch.setattr(torch.ops.vllm, "hcu_lightop_qwen_rmsnorm_gated",
                        runtime.plugin._hcu_lightop_qwen_rmsnorm_gated_fake)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    with FakeTensorMode(), torch.no_grad():
        layer = runtime.norm(128, norm_before_gate=True, activation="silu",
                             device="cuda", dtype=torch.bfloat16)
        assert layer._core_uses_fla

        def forward(inputs):
            return layer(inputs, inputs.clone())

        compiled = torch.compile(forward, backend=backend, fullgraph=True)
        for tokens in (2, 3, 16384):
            inputs = torch.empty(tokens, 16, 128, device="cuda", dtype=torch.bfloat16)
            if unbacked:
                mark_unbacked(inputs, 0, strict=True)
            else:
                torch._dynamo.mark_dynamic(inputs, 0)
            assert compiled(inputs).shape == inputs.shape
    assert len(graphs) == 1


def test_core_conflicting_norm_directives_still_raise(model_runtime):
    model_runtime.config.custom_ops = ["none", "+rms_norm_gated", "-rms_norm_gated"]
    with pytest.raises(ValueError, match="both enable and disable"):
        model_runtime.norm(128)


def _gemma_model_runtime(runtime, monkeypatch):
    namespace = runtime.custom_op.__dict__
    base = _load_class(_source("model_executor/layers/layernorm.py"), "GemmaRMSNorm", namespace)
    layernorm = sys.modules["vllm.model_executor.layers.layernorm"]
    monkeypatch.setattr(layernorm, "GemmaRMSNorm", base, raising=False)
    path = Path(gdn_decode.__file__).with_name("gemma_rms_norm.py")
    spec = importlib.util.spec_from_file_location("hcu_vllm_das._gemma_model_contract", path)
    plugin = importlib.util.module_from_spec(spec)
    plugin.__package__ = "hcu_vllm_das"
    spec.loader.exec_module(plugin)
    return base, plugin


@pytest.mark.parametrize("custom_ops", [["all"], ["none"], ["all", "-gemma_rms_norm"],
    ["none", "-gemma_rms_norm"], ["none", "+gemma_rms_norm"]])
@pytest.mark.parametrize("switch", ["default", "master-off", "child-off"])
@pytest.mark.parametrize("fused", [False, True])
def test_complete_gemma_oot_respects_core_directives(model_runtime, monkeypatch, custom_ops, switch, fused):
    r = model_runtime
    base, plugin = _gemma_model_runtime(r, monkeypatch)
    r.config.custom_ops = custom_ops
    if switch == "master-off":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    if switch == "child-off":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", "0")
    calls = []

    def core_cuda(self, x, residual=None):
        calls.append("core")
        return self.forward_native(x, residual)

    monkeypatch.setattr(base, "forward_cuda", core_cuda)
    layer = base(128)
    layer.weight = torch.nn.Parameter(CudaTensor(torch.randn(128)), requires_grad=False)

    def gemma(x, weight, epsilon, *, out):
        calls.append("gemma")
        out.copy_(layer.forward_native(x))

    def gemma_fused(x, residual, weight, epsilon):
        calls.append("gemma-fused")
        out, summed = layer.forward_native(x, residual)
        x.copy_(out)
        residual.copy_(summed)

    monkeypatch.setattr(plugin, "_lightop", lambda: SimpleNamespace(
        gemma_rmsnorm=gemma, gemma_fused_add_rmsnorm=gemma_fused))
    monkeypatch.setattr(torch.ops.vllm, "hcu_gemma_rmsnorm_forward_lightop",
                        plugin._gemma_rms_norm_impl, raising=False)
    monkeypatch.setattr(torch.ops.vllm, "hcu_gemma_fused_add_rms_norm_lightop",
                        plugin._gemma_fused_add_rms_norm_impl, raising=False)
    x = CudaTensor(torch.randn(4, 128))
    residual = CudaTensor(torch.randn_like(x)) if fused else None
    before_x = x.clone()
    before_residual = residual.clone() if fused else None
    expected = layer.forward_native(x, residual)
    with torch.no_grad():
        output = layer(x, residual)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(x, before_x)
    if fused:
        torch.testing.assert_close(residual, before_residual)
        assert output[0].data_ptr() != x.data_ptr()
        assert output[1].data_ptr() != residual.data_ptr()
    native = "-gemma_rms_norm" in custom_ops or (custom_ops == ["none"] and switch != "default")
    assert (layer._forward_method.__name__ == "forward_native") == native
    vendor = "gemma-fused" if fused else "gemma"
    assert calls == ([] if native else [vendor if switch == "default" else "core"])


def test_core_conflicting_gemma_directives_still_raise(model_runtime, monkeypatch):
    base, _ = _gemma_model_runtime(model_runtime, monkeypatch)
    model_runtime.config.custom_ops = ["none", "+gemma_rms_norm", "-gemma_rms_norm"]
    with pytest.raises(ValueError, match="both enable and disable"):
        base(128)


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_core_mtp_forward_hits_selected_vendor_instead_of_independent_fused_kernel(model_runtime, monkeypatch, backend):
    r = model_runtime
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    r.decode_mode.append(True)
    original = r.construct(speculative=True)
    with torch.no_grad(): original(CudaTensor(torch.randn(4, 32)))
    assert any(name == "core-fused-mtp" for name, _ in r.calls), "baseline bypass must be reachable"
    r.calls.clear()
    assert gdn_decode.install(importer=r.leaves.__getitem__, aiter_importer=lambda _: r.aiter,
                              boltops_importer=lambda _: r.boltops)
    model = r.construct(speculative=True)
    assert not model.enable_fused_gdn_spec_decode
    with torch.no_grad(): model(CudaTensor(torch.randn(4, 32)))
    assert any(name == backend for name, _ in r.calls)
    assert not any(name == "core-fused-mtp" for name, _ in r.calls)
    gdn_decode.check_health()
    for rollback in ("triton", "master-off"):
        r.calls.clear()
        if rollback == "triton":
            monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "triton")
        else:
            monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
            monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        assert model.enable_fused_gdn_spec_decode
        with torch.no_grad(): model(CudaTensor(torch.randn(4, 32)))
        assert any(name == "core-fused-mtp" for name, _ in r.calls)
        assert not any(name in ("hcu-aiter", "hcu-boltops") for name, _ in r.calls)


@pytest.mark.parametrize("counterexample", ["core-triton", "no-mtp", "fp16", "interleaved",
    "mixed-decode", "no-spec", "over-capacity"])
def test_core_fused_mtp_counterexamples(model_runtime, counterexample):
    r = model_runtime
    if counterexample == "core-triton": r.envs.VLLM_GDN_DECODE_KERNEL = "triton"
    model = r.construct(speculative=counterexample != "no-mtp",
                        dtype=torch.float16 if counterexample == "fp16" else torch.bfloat16,
                        interleaved=counterexample == "interleaved")
    if counterexample == "mixed-decode": r.metadata.num_decodes = 1
    if counterexample == "no-spec": r.metadata.num_spec_decodes = 0
    if counterexample == "over-capacity":
        r.metadata.spec_state_indices_tensor = torch.ones(1, 9, dtype=torch.int32)
    assert not (model.enable_fused_gdn_spec_decode and model._can_use_fused_gdn_mtp_decode(r.metadata))


@pytest.mark.parametrize("use_replay", [False, True])
def test_qwen4_replay_preserves_core_norm_dispatch(model_runtime, monkeypatch, use_replay):
    r = model_runtime
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-aiter")
    r.decode_mode.append(True)
    assert gdn_decode.install(importer=r.leaves.__getitem__, aiter_importer=lambda _: r.aiter,
                              boltops_importer=lambda _: r.boltops)
    model = r.construct(speculative=True)

    def decode(layer, qkv, b, a, out, conv_update):
        assert conv_update is r.core.causal_conv1d_update
        if use_replay:
            out.fill_(0.5)
        return use_replay

    model._hcu_gdn_replay = SimpleNamespace(decode=decode)
    assert not model.enable_fused_gdn_spec_decode
    with torch.no_grad():
        model(CudaTensor(torch.randn(4, 32)))
    assert ("lightop", (64, 128)) in r.calls
    assert any(name == "hcu-aiter" for name, _ in r.calls) == (not use_replay)
    assert not any(name == "core-fused-mtp" for name, _ in r.calls)
