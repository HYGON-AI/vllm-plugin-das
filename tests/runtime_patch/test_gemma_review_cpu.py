"""Fresh CPU regressions for real Gemma policy/forward/take Python paths.

Native norm/quant/GEMM are CPU fixtures, not HCU mathematical qualification.
The fresh subprocess keeps custom-op registration and module fixtures isolated.
"""
import os
from pathlib import Path
import subprocess
import sys


def test_gemma_review_cpu_suite_in_fresh_process():
    child = subprocess.run(
        [sys.executable, '-B', __file__, '--run-cpu-suite'],
        env=dict(os.environ, VLLM_PLUGINS='__disabled__', HIP_VISIBLE_DEVICES='-1',
                 CUDA_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1'),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90,
    )
    # Keep raw subprocess output out of pytest diagnostics, including --showlocals.
    status = child.returncode
    completed = b'CPU_GEMMA_REVIEW_PASSED ' in child.stdout
    del child
    assert status == 0 and completed, 'Run this file with --run-cpu-suite locally for details'


def _run_cpu_suite():
    import ast
    import importlib.util
    import importlib.machinery
    import json
    import types
    import unittest
    from unittest.mock import patch
    import torch

    repo = Path(__file__).resolve().parents[2]
    os.environ.update(VLLM_HCU_USE_CUSTOM_OPS='1', VLLM_HCU_GEMMA_NORM_QUANT='1',
                      VLLM_HCU_GEMMA_NORM_QUANT_COMPILE='1',
                      VLLM_HCU_USE_FUSED_RMS_QUANT='1')
    os.environ.pop('VLLM_HCU_GEMMA_NORM_QUANT_BOUND_ONLY', None)

    def package(name, path=None):
        m = types.ModuleType(name)
        m.__path__ = [str(path)] if path else []
        m.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = m
        if '.' in name:
            parent, attr = name.rsplit('.', 1)
            if parent in sys.modules:
                setattr(sys.modules[parent], attr, m)
        return m

    package('vllm_hcu', repo / 'vllm_hcu')
    package('vllm_hcu.ops', repo / 'vllm_hcu/ops')
    package('vllm_hcu.platforms', repo / 'vllm_hcu/platforms')
    package('vllm_hcu.patch', repo / 'vllm_hcu/patch')
    package('vllm_hcu.patch.worker', repo / 'vllm_hcu/patch/worker')
    package('vllm_hcu.patch.worker.op_opt', repo / 'vllm_hcu/patch/worker/op_opt')
    for name in ('vllm', 'vllm.model_executor', 'vllm.model_executor.layers'):
        package(name)
    package('vllm.model_executor.models')
    missing = package('vllm.model_executor.models.utils')
    missing.PPMissingLayer = type('PPMissingLayer', (torch.nn.Identity,), {})
    log = package('vllm.logger')
    logger = types.SimpleNamespace(info=lambda *a, **k: None, info_once=lambda *a, **k: None)
    log.init_logger = lambda name: logger
    layernorm = package('vllm.model_executor.layers.layernorm')
    events = dict(norm=0, quant=0, gemm=[])

    class GemmaRMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2048, dtype=torch.bfloat16), requires_grad=False)
            self.variance_epsilon = 1e-6

        @staticmethod
        def register_oot(cls):
            return cls

        def forward(self, x, residual=None):
            return self.forward_hip(x, residual)

        def forward_native(self, x, residual=None):
            if residual is None:
                out = x.clone()
                native_norm(x, self.weight, self.variance_epsilon, out)
                return out
            native_add(x, residual, self.weight, self.variance_epsilon)
            return x, residual

    layernorm.GemmaRMSNorm = GemmaRMSNorm
    package('lightop')
    norm_module, quant_module, gemm_module = [package('lightop.' + n) for n in ('norm', 'quant', 'gemm_ops')]

    def native_norm(x, weight, eps, out):
        events['norm'] += 1
        value = x.float()
        out.copy_((value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
                   * (weight.float() + 1)).to(x.dtype))

    def native_add(x, residual, weight, eps):
        value = x.float() + residual.float()
        residual.copy_(value.to(residual.dtype))
        native_norm(value, weight, eps, x)

    def quantize(x):
        events['quant'] += 1
        peak = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10)
        return torch.round(x.float() * (127 / peak)).to(torch.int8), peak / 127

    def gemm(q, weight, scale, weight_scale, m, n, k, layout, dtype):
        events['gemm'].append((q.clone(), scale.clone()))
        return True, ((q.float() * scale) @ weight.float().T * weight_scale.reshape(1, n)).to(dtype)

    norm_module.gemma_rmsnorm, norm_module.gemma_fused_add_rmsnorm = native_norm, native_add
    quant_module.per_token_quant_int8, gemm_module.hipblaslt_w8a8_gemm = quantize, gemm

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, repo / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        parent, attr = name.rsplit('.', 1)
        setattr(sys.modules[parent], attr, module)
        return module

    stub_triton = importlib.util.find_spec('triton') is None
    if stub_triton:
        # This subprocess never launches kernels. Provide only the decorators
        # and annotations needed to import them on a CPU-only PyTorch build.
        package('triton').jit = lambda fn: fn
        package('triton.language').constexpr = int
        package('triton.language.extra').libdevice = None

    load('vllm_hcu.platforms.envs', 'vllm_hcu/platforms/envs.py')
    quant = load('vllm_hcu.ops.gemma_norm_quant', 'vllm_hcu/ops/gemma_norm_quant.py')
    if stub_triton:
        for name in ('triton.language.extra', 'triton.language', 'triton'):
            del sys.modules[name]
    norm = load('vllm_hcu.ops.gemma_rms_norm', 'vllm_hcu/ops/gemma_rms_norm.py')
    int8 = load('vllm_hcu.ops.review_int8_runtime', 'vllm_hcu/model_executor/layers/quantization/int8_runtime.py')
    # Admit CPU geometry only in this fixture; production device/shape admission
    # remains unchanged and must pass the separate real HCU device test.
    quant.supports_graph = lambda *a: True
    binding = __import__('vllm_hcu.patch.worker.op_opt.patch_qwen_gemma_binding', fromlist=['apply_to_module'])

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((1, 2048), dtype=torch.int8), requires_grad=False)
            self.tp_size = 1
            self.quant_method = types.SimpleNamespace(supports_quanted_inputs=lambda: True)
            self.last_carrier = None

        def forward(self, x):
            self.last_carrier = quant.take(self, x)
            return int8.apply_int8_linear(x, self.weight, torch.ones((1, 1)), x.dtype,
                                          x_and_scale_quanted=self.last_carrier)

    class Attention(torch.nn.Module):
        def forward(self, x):
            return self.qkv_proj(x)

    class Decoder(torch.nn.Module):
        def forward(self, x):
            return self.self_attn(self.input_layernorm(x))

    assert quant._stock_type('HcuGemmaRMSNorm') is norm.HcuGemmaRMSNorm
    stock = (Decoder, norm.HcuGemmaRMSNorm, Attention, Projection)
    quant._stock_type = {cls.__name__: cls for cls in stock}.get

    def make_decoder(attention_cls=Attention):
        decoder = Decoder()
        decoder.input_layernorm = norm.HcuGemmaRMSNorm()
        decoder.self_attn = attention_cls()
        decoder.self_attn.qkv_proj = Projection()
        return decoder

    def bound_pair(attention_cls=Attention):
        decoder = make_decoder(attention_cls)
        producer, consumer = decoder.input_layernorm, decoder.self_attn.qkv_proj
        model = types.SimpleNamespace(language_model=types.SimpleNamespace(model=types.SimpleNamespace(
            layers=[decoder])))
        quant.bind_model(model)
        object.__setattr__(consumer, '_test_decoder', decoder)
        return producer, consumer

    class Contracts(unittest.TestCase):
        def setUp(self):
            os.environ['VLLM_HCU_USE_CUSTOM_OPS'] = '1'
            quant.COMPILED_ENABLED = True
            events.update(norm=0, quant=0, gemm=[])

        def test_only_local_pipeline_layers_bind(self):
            local = make_decoder()
            layers = [missing.PPMissingLayer(), local, missing.PPMissingLayer()]
            model = types.SimpleNamespace(language_model=types.SimpleNamespace(
                model=types.SimpleNamespace(layers=layers)))
            quant.bind_model(model)
            self.assertIs(local.self_attn.qkv_proj._hcu_gemma_norm_producer, local.input_layernorm)
            layers.pop(1)
            quant.bind_model(model)

        def test_validate_all_layers_before_binding(self):
            for tp, dtype in ((2, torch.int8), (1, torch.bfloat16)):
                with self.subTest(tp=tp, dtype=dtype):
                    layers = [make_decoder(), make_decoder()]
                    model = types.SimpleNamespace(language_model=types.SimpleNamespace(
                        model=types.SimpleNamespace(layers=layers)))
                    bad = layers[1].self_attn.qkv_proj
                    bad.tp_size = tp
                    bad.weight = torch.nn.Parameter(bad.weight.to(dtype), requires_grad=False)
                    with self.assertRaisesRegex(RuntimeError, f'layer=1, tp_size={tp}, dtype={dtype}'):
                        quant.bind_model(model)
                    for layer in layers:
                        for name in ('_hcu_gemma_bound', '_hcu_gemma_packed', '_hcu_gemma_input_parent_refs'):
                            self.assertFalse(hasattr(layer.input_layernorm, name))
                        self.assertFalse(hasattr(layer.self_attn.qkv_proj, '_hcu_gemma_norm_producer'))
                    layers[1].self_attn.qkv_proj = Projection()
                    quant.bind_model(model)
                    for layer in layers:
                        self.assertTrue(layer.input_layernorm._hcu_gemma_bound)
                        self.assertIs(layer.self_attn.qkv_proj._hcu_gemma_norm_producer, layer.input_layernorm)
                        self.assertIs(layer.input_layernorm._hcu_gemma_input_parent_refs[0](), layer.self_attn)

        def test_master_off_binding_does_not_touch_incompatible_model(self):
            os.environ['VLLM_HCU_USE_CUSTOM_OPS'] = '0'
            module = types.ModuleType(binding.TARGET_MODULE)
            self.assertFalse(binding.apply_to_module(module))
            quant.bind_model(object())

        def test_master_off_after_constructor_wrapper_skips_bind(self):
            module = types.ModuleType(binding.TARGET_MODULE)
            class Model:
                def __init__(self, token): self.token = token
            module.Qwen3_5MoeForConditionalGeneration = Model
            self.assertTrue(binding.apply_to_module(module))
            os.environ['VLLM_HCU_USE_CUSTOM_OPS'] = '0'
            self.assertEqual(Model('BF16/TP2').token, 'BF16/TP2')

        def test_unbound_default_has_no_unused_int8_output(self):
            self.assertTrue(quant.BOUND_ONLY)
            with torch.inference_mode():
                out = norm.HcuGemmaRMSNorm()(torch.ones(4, 2048, dtype=torch.bfloat16))
            self.assertEqual(events['quant'], 0)
            self.assertTrue(torch.isfinite(out).all())

        def test_disabled_quant_preserves_plain_norm_and_residual(self):
            layer = norm.HcuGemmaRMSNorm()
            with patch.object(norm, 'gemma_norm_quant', None), torch.inference_mode():
                for run in (layer, torch.compile(layer, backend='eager', fullgraph=True)):
                    x = torch.ones(4, 2048, dtype=torch.bfloat16)
                    self.assertIsNot(run(x), x)
                    residual = torch.full_like(x, 2)
                    y, updated = run(x, residual)
                    self.assertIs(y, x)
                    self.assertIs(updated, residual)
                    self.assertTrue(torch.all(updated == 3))
                    self.assertTrue(torch.all(y == 1))
            self.assertEqual(events['quant'], 0)

        def test_compile_flag_eager_requantizes_without_unused_carrier(self):
            producer, consumer = bound_pair()
            with torch.inference_mode():
                x = producer(torch.ones(4, 2048, dtype=torch.bfloat16))
                consumer(x)
                self.assertIsNone(consumer.last_carrier)
                self.assertIsNone(quant.take(consumer, x))
            self.assertIsNone(producer._hcu_gemma_packed)
            self.assertEqual(events['quant'], 1)  # Consumer only, no unused pack.

        def test_compile_flag_eager_direct_write_requantizes_current_input(self):
            producer, consumer = bound_pair()
            self.assertTrue(quant.COMPILED_ENABLED)
            self.assertFalse(producer._forward_hooks or consumer._forward_pre_hooks)
            with torch.inference_mode():
                x = producer(torch.ones(4, 2048, dtype=torch.bfloat16))
                x.neg_()
                consumer(x)
            self.assertIsNone(consumer.last_carrier)
            self.assertIsNone(producer._hcu_gemma_packed)
            self.assertEqual(events['quant'], 1)
            q, scale = events['gemm'][-1]
            self.assertTrue(torch.all(q.float() * scale < 0))

        def test_late_consumer_prehook_never_uses_stale_positive_operand(self):
            producer, consumer = bound_pair()
            consumer.register_forward_pre_hook(lambda module, args: (args[0].neg_(),))
            with torch.inference_mode(): consumer(producer(torch.ones(4, 2048, dtype=torch.bfloat16)))
            self.assertIsNone(consumer.last_carrier)
            q, scale = events['gemm'][-1]
            self.assertTrue(torch.all(q.float() * scale < 0))

        def test_late_producer_posthook_does_not_create_or_pass_carrier(self):
            producer, consumer = bound_pair()
            producer.register_forward_hook(lambda module, args, output: output.neg_())
            with torch.inference_mode(): consumer(producer(torch.ones(4, 2048, dtype=torch.bfloat16)))
            self.assertIsNone(consumer.last_carrier)
            self.assertIsNone(producer._hcu_gemma_packed)
            self.assertEqual(events['quant'], 1)  # Consumer quantization only.
            q, scale = events['gemm'][-1]
            self.assertTrue(torch.all(q.float() * scale < 0))

        def test_late_attention_parent_prehook_never_uses_stale_operand(self):
            producer, consumer = bound_pair()
            attention = consumer._test_decoder.self_attn
            attention.register_forward_pre_hook(lambda module, args: (args[0].neg_(),))
            with torch.inference_mode():
                attention(producer(torch.ones(4, 2048, dtype=torch.bfloat16)))
            self.assertIsNone(consumer.last_carrier)
            self.assertIsNone(producer._hcu_gemma_packed)
            self.assertEqual(events['quant'], 1)
            q, scale = events['gemm'][-1]
            self.assertTrue(torch.all(q.float() * scale < 0))

        def test_binding_does_not_duplicate_registered_modules(self):
            producer, consumer = bound_pair()
            self.assertEqual(list(producer.state_dict()), ['weight'])
            self.assertEqual(list(consumer.state_dict()), ['weight'])

        def test_eager_version_mutation_declines_cached_carrier(self):
            quant.COMPILED_ENABLED = False
            producer, consumer = norm.HcuGemmaRMSNorm(), Projection()
            for binding in (None, producer):
                with self.subTest(bound=binding is not None), torch.no_grad():
                    object.__setattr__(consumer, '_hcu_gemma_norm_producer', binding)
                    out = torch.ones(4, 2048, dtype=torch.bfloat16)
                    with patch.object(quant, '_execute', return_value=(out, *quantize(out))):
                        quant.apply(out, None, producer.weight, producer=producer)
                    out.neg_()
                    self.assertIsNone(quant.take(consumer, out))
                    self.assertFalse(hasattr(out, quant._CARRIER_ATTRIBUTE))

        def test_eager_add_invalidates_both_operands_even_on_fallback(self):
            first, second, consumer = norm.HcuGemmaRMSNorm(), norm.HcuGemmaRMSNorm(), Projection()

            def add(x, residual, weight, eps):
                # Emulate native writes that do not bump PyTorch versions.
                native_add(x.data, residual.data, weight, eps)

            def execute(x, residual, weight):
                if residual is not None:
                    add(x, residual, weight, 1e-6)
                return x, *quantize(x)

            with (torch.no_grad(), patch.object(quant, 'COMPILED_ENABLED', False),
                  patch.object(quant, 'BOUND_ONLY', False),
                  patch.object(quant, 'supports', return_value=True),
                  patch.object(quant, '_execute', execute),
                  patch.object(norm_module, 'gemma_fused_add_rmsnorm', add)):
                x = torch.ones(4, 2048, dtype=torch.bfloat16)
                output, residual = second(-2 * x, first(x.clone()))
                self.assertTrue(residual.eq(-1).all())
                self.assertIsNone(quant.take(consumer, residual))
                self.assertTrue(quant.take(consumer, output)[0].eq(-127).all())
                second.register_forward_hook(lambda *args: None)
                output, _ = second(first(x.clone()), -2 * x)
                self.assertTrue(output.eq(-1).all())
                self.assertIsNone(quant.take(consumer, output))

        def test_eager_declines_wrapped_quant_method(self):
            class Method:
                def supports_quanted_inputs(self):
                    return True

                def apply(self, x, packed):
                    return packed if packed is not None else quantize(x)

                _vllm_hcu_slimquant_apply = apply

            quant.COMPILED_ENABLED = False
            producer, consumer = norm.HcuGemmaRMSNorm(), Projection()
            method = consumer.quant_method = Method()
            original = method.apply
            with torch.no_grad():
                x = torch.ones(4, 2048, dtype=torch.bfloat16)
                with patch.object(quant, '_execute', return_value=(x, *quantize(x))):
                    quant.apply(x, None, producer.weight, producer=producer)
                method.apply = lambda x, packed: original(x.neg_(), packed)
                q, _ = method.apply(x, quant.take(consumer, x))
                self.assertTrue(q.eq(-127).all())

        def test_eager_checks_policy_only_for_a_pending_operand(self):
            quant.COMPILED_ENABLED = False
            producer, consumer = norm.HcuGemmaRMSNorm(), Projection()
            x = torch.ones(4, 2048, dtype=torch.bfloat16)
            pair = quantize(x)
            with patch.object(quant, 'fusion_available', wraps=quant.fusion_available) as policy:
                with patch.object(quant, '_execute', return_value=(x, *pair)):
                    quant.apply(x, None, producer.weight, producer=producer)
                q, scale = quant.take(consumer, x)
                self.assertIs(q, pair[0])
                self.assertIs(scale, pair[1])
                self.assertIsNone(quant.take(consumer, x))
                policy.assert_called_once_with()

        def test_row_parallel_split_requantizes_local_width(self):
            source = ast.parse((repo / 'vllm_hcu/model_executor/layers/linear.py').read_text())
            cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'RowParallelLinear')
            f = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_forward_with_hcu_quanted')
            ns = dict(torch=torch, Parameter=torch.nn.Parameter,
                      split_tensor_along_last_dim=lambda x, num_partitions: torch.chunk(x, num_partitions, -1),
                      tensor_model_parallel_all_reduce=lambda x: x)
            exec(compile(ast.Module(body=[f], type_ignores=[]), 'actual_RowParallelLinear', 'exec'), ns)
            layer = types.SimpleNamespace(input_is_parallel=False, tp_size=2, tp_rank=0,
                skip_bias_add=False, bias=None, reduce_results=False, return_bias=False)
            def apply(layer, x, bias, x_and_scale_quanted=None):
                return int8.apply_int8_linear(x, torch.ones((1, 1024), dtype=torch.int8),
                    torch.ones((1, 1)), x.dtype, x_and_scale_quanted=x_and_scale_quanted)
            layer.quant_method = types.SimpleNamespace(supports_quanted_inputs=lambda: True, apply=apply)
            with torch.no_grad():
                x = torch.ones(4, 2048, dtype=torch.bfloat16)
                output = ns[f.name](layer, x, (torch.ones_like(x, dtype=torch.int8), torch.ones((4, 1))))
            self.assertEqual(tuple(output.shape), (4, 1))
            self.assertEqual(tuple(events['gemm'][-1][0].shape), (4, 1024))

        def test_attention_subclass_before_binding_requantizes_after_in_place_change(self):
            class DecoratedAttention(Attention):
                def forward(self, x):
                    return super().forward(x.neg_())

            producer, consumer = bound_pair(DecoratedAttention)
            decoder = consumer._test_decoder
            with torch.inference_mode():
                x = torch.ones(4, 2048, dtype=torch.bfloat16)
                for run in (decoder, torch.compile(decoder, backend='eager', fullgraph=True)):
                    self.assertTrue(run(x).eq(-2048).all())
                    self.assertIsNone(consumer.last_carrier)
            self.assertFalse(getattr(producer, '_hcu_gemma_bound', False))

        def test_compiled_wrappers_requantize_after_in_place_change(self):
            import functools

            producer, consumer = bound_pair()
            decoder = consumer._test_decoder
            x = torch.ones(4, 2048, dtype=torch.bfloat16)

            def wrap(original, post):
                @functools.wraps(original)
                def negate(*args):
                    if post:
                        return original(*args).neg_()
                    args[-1].neg_()
                    return original(*args)
                return negate

            with torch.inference_mode():
                compiled = torch.compile(decoder, backend='eager', fullgraph=True)
                self.assertTrue(compiled(x).eq(2048).all())
                self.assertIsNotNone(consumer.last_carrier)
                for obj in (producer, type(decoder.self_attn), consumer):
                    with self.subTest(target=obj), patch.object(
                        obj, 'forward', wrap(obj.forward, obj is producer)
                    ):
                        self.assertTrue(compiled(x).eq(-2048).all())
                        self.assertIsNone(consumer.last_carrier)

                class Proxy(torch.nn.Module):
                    def forward(self, x):
                        return consumer(x.neg_())

                with patch.object(decoder.self_attn, 'qkv_proj', Proxy()):
                    self.assertTrue(compiled(x).eq(-2048).all())
                    self.assertIsNone(consumer.last_carrier)

                def preprocess(self, x):
                    return self.qkv_proj(x.neg_())

                saved = Attention.forward.__code__
                try:
                    Attention.forward.__code__ = preprocess.__code__
                    self.assertTrue(compiled(x).eq(-2048).all())
                    self.assertIsNone(consumer.last_carrier)
                finally:
                    Attention.forward.__code__ = saved
                self.assertTrue(compiled(x).eq(2048).all())
                self.assertIsNotNone(consumer.last_carrier)

        def test_bound_hook_free_fullgraph_changed_input(self):
            producer, consumer = bound_pair()
            def pipeline(x):
                y = producer(x)
                packed = quant.take(consumer, y)
                return y, packed[0], packed[1]
            calls = []
            def backend(graph, inputs): calls.append(graph.code); return graph.forward
            with torch.inference_mode():
                compiled = torch.compile(pipeline, fullgraph=True, backend=backend)
                for value in (1., -2.):
                    x = torch.full((4, 2048), value, dtype=torch.bfloat16)
                    expected_y = producer(x)
                    expected = (expected_y, *quantize(expected_y))
                    actual = compiled(x)
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))
            self.assertEqual(len(calls), 1)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise SystemExit(1)
    assert not torch.cuda.is_initialized()
    print('CPU_GEMMA_REVIEW_PASSED', json.dumps(dict(tests=result.testsRun,
          scope='Actual policy/binding/forward/take/INT8 validation with CPU norm/quant/GEMM and fake Core base; not HCU math',
          GPU_initialized=False)))


if __name__ == '__main__':
    if sys.argv[1:] != ['--run-cpu-suite']:
        raise SystemExit('Use pytest, or explicitly --run-cpu-suite in an isolated CPU process')
    _run_cpu_suite()
