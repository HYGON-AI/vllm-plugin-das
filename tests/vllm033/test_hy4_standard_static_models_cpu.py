"""Static HY4 lifecycle uses standard target metadata and checkpoint boundaries."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models import hy4_static as owned
from test_hy4_standard_static_scope_cpu import config


def static_config(*, inner=False, recording=True):
    cfg = config(inner=inner)
    cfg.parallel_config.expert_placement_strategy = 'linear'
    cfg.parallel_config.enable_ep_weight_filter = False
    cfg.kernel_config = NS(moe_backend='deep_gemm')
    cfg.model_config.model = '/models/current-standard-hy4'
    cfg.model_config.quantization = 'hcu_hy4_ct_w4a8'
    cfg.cache_config.swa_bounded_replay = False
    key = 'expert_map_record_path' if recording else 'expert_map_path'
    cfg.additional_config = {'hcu_static_eplb': {
        key: '/tmp/new-standard-map.json', 'num_redundant_experts': 16}}
    if recording:
        cfg.additional_config['hcu_static_eplb']['record_start_file'] = '/tmp/start-recording'
    return cfg


@pytest.mark.parametrize('inner', [False, True])
def test_calibration_preflight_never_loads_a_not_yet_generated_map(inner, monkeypatch):
    from hcu_adapter.bridges import vllm as bridge

    monkeypatch.setattr(bridge, 'require_extension_healthy', lambda name: None)
    monkeypatch.setattr(owned, 'load_hy4_plan',
                        lambda *a, **kw: pytest.fail('calibration tried to load a map'))
    assert owned._preflight(static_config(inner=inner), draft=False) is None


def test_calibration_load_and_postload_keep_native_identity_weights(monkeypatch):
    model = owned.HcuHY4StaticForCausalLM.__new__(owned.HcuHY4StaticForCausalLM)
    torch.nn.Module.__init__(model)
    model._hcu_static_cfg = static_config(inner=True)
    model._hcu_static_expected_plan = None
    assert model._bind_static() is None
    assert model._bind_static(bind_weight_loaders=False) is None


def test_standard_target_load_excludes_checkpoint_dfly_weights_only(monkeypatch):
    model = owned.HcuHY4StaticForCausalLM.__new__(owned.HcuHY4StaticForCausalLM)
    torch.nn.Module.__init__(model)
    model._hcu_static_cfg = static_config(inner=True)
    monkeypatch.setattr(model, '_bind_static', lambda **kw: None)
    seen = []
    monkeypatch.setattr(owned.native.HYV4ForCausalLM, 'load_weights',
                        lambda self, weights: seen.extend(weights) or {'loaded'})
    value = torch.tensor(3.)
    assert model.load_weights(iter([
        ('model.layers.1.mlp.weight', value),
        ('model.dfly_layers.0.weight', value),
        ('unknown_target.weight', value),
    ])) == {'loaded'}
    assert [name for name, _ in seen] == [
        'model.layers.1.mlp.weight', 'unknown_target.weight']


def test_deployment_preflight_uses_text_expert_and_sparse_layer_counts(monkeypatch):
    from hcu_adapter.bridges import vllm as bridge

    monkeypatch.setattr(bridge, 'require_extension_healthy', lambda name: None)
    seen = []
    marker = object()
    monkeypatch.setattr(owned, 'load_hy4_plan',
                        lambda path, **kw: seen.append((path, kw)) or marker)
    assert owned._preflight(static_config(recording=False), draft=False) is marker
    assert seen == [('/tmp/new-standard-map.json', {
        'model_key': 'HYV4ForCausalLM',
        'expected_model_name': '/models/current-standard-hy4',
        'expected_shape': (77, 272), 'num_logical_experts': 256,
        'num_redundant_experts': 16})]


def test_standard_static_protocol_uses_inner_shared_expert_metadata():
    model = NS()
    layer = NS(experts=object(), n_logical_experts=256, n_physical_experts=272,
               n_local_physical_experts=17, n_routed_experts=256,
               n_redundant_experts=16)
    owned._publish_protocol(model, [layer], static_config())
    assert model.num_shared_experts == 1
    assert model.num_moe_layers == 1
    assert model.num_physical_experts == 272


def test_standard_static_decoder_uses_standard_attention_and_static_moe(monkeypatch):
    from vllm.config import CompilationConfig, set_current_vllm_config
    from hcu_vllm_das.models.hy4_standard import static as standard_static
    from hcu_vllm_das.models.hy4_standard.model import HYV4StandardDecoderLayer
    from hcu_vllm_das.models.hy4_standard.attention import HYV4StandardAttention

    cls = standard_static.HYV4StandardStaticDecoderLayer
    assert issubclass(cls, HYV4StandardDecoderLayer)
    calls = []

    def attention_init(self, **kwargs):
        torch.nn.Module.__init__(self)
        calls.append(('standard-attention', kwargs['layer_idx']))

    def moe_init(self, config, quant_config=None, prefix='', **kwargs):
        torch.nn.Module.__init__(self)
        calls.append(('static-moe', prefix))

    monkeypatch.setattr(HYV4StandardAttention, '__init__', attention_init)
    monkeypatch.setattr(owned.HcuHY4StaticMoE, '__init__', moe_init)
    # Communication and vendor hyper-connections are device-only leaves.
    monkeypatch.setitem(cls.__init__.__globals__, 'HYV4HCLayer',
                        lambda *a, **kw: torch.nn.Identity())
    hf = NS(hidden_size=8, num_attention_heads=1, qk_nope_head_dim=2,
            qk_rope_head_dim=2, v_head_dim=2, q_lora_rank=2, kv_lora_rank=2,
            rms_norm_eps=1e-6, mlp_layer_types=['dense', 'sparse'])
    cfg = NS(compilation_config=CompilationConfig(mode=0, custom_ops=['none']))
    with set_current_vllm_config(cfg):
        layer = cls(config=hf, vllm_config=cfg, prefix='model.layers.1')
    assert isinstance(layer.self_attn, HYV4StandardAttention)
    assert isinstance(layer.mlp, owned.HcuHY4StaticMoE)
    assert calls == [('standard-attention', 1), ('static-moe', 'model.layers.1.mlp')]
    assert owned.native.HYV4DecoderLayer.__init__.__globals__['HYV4MoEFused'] is owned.moe.HYV4MoEFused


def test_vl_static_factory_requires_explicit_options_and_exact_owner(monkeypatch):
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.model_executor.models import ModelRegistry
    from hcu_adapter.bridges import vllm as bridge
    from hcu_vllm_das.models.hy4_standard import vl_model, pd_runtime

    cfg = static_config()
    cfg.compilation_config = NS(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(pd_runtime, 'runtime_role', lambda cfg: 'producer')
    monkeypatch.setattr(bridge, 'require_extension_healthy', lambda name: None)
    monkeypatch.setitem(ModelRegistry.models, 'HYV4ForCausalLM', NS(
        module_name='hcu_vllm_das.models.hy4_static', class_name='HcuHY4StaticForCausalLM'))
    assert vl_model.validate_vl_runtime(cfg) == 'producer'
    cfg.additional_config = {}
    with pytest.raises(ValueError, match='factory|static'):
        vl_model.validate_vl_runtime(cfg)


@pytest.mark.parametrize('embeds,record', [(False, True), (True, True), (False, False)])
def test_standard_calibration_forward_counts_token_axis_and_steps_after_success(embeds, record, monkeypatch):
    from hcu_vllm_das.models.hy4_standard import static as standard_static
    from hcu_vllm_das.models.hy4_standard.model import HYV4StandardModel

    cls = standard_static.HYV4StandardStaticModel
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    events = []
    model._hcu_static_eplb_session = NS(
        prepare=lambda rows: events.append(('prepare', rows)) or record,
        step=lambda: events.append('step'))
    sentinel = object()

    def native_forward(self, *args, **kwargs):
        events.append('forward')
        return sentinel

    monkeypatch.setattr(HYV4StandardModel, 'forward', native_forward)
    ids = None if embeds else torch.arange(7)
    positions = torch.zeros(3, 7, dtype=torch.long)
    inputs = torch.zeros(7, 8) if embeds else None
    assert model.forward(ids, positions, inputs_embeds=inputs) is sentinel
    assert events == [('prepare', 7), 'forward'] + (['step'] if record else [])


def test_calibration_session_is_attached_to_the_actual_forward_backbone(monkeypatch):
    model = owned.HcuHY4StaticForCausalLM.__new__(owned.HcuHY4StaticForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    model._hcu_static_cfg = static_config(inner=True)
    model._hcu_static_expected_plan = None
    monkeypatch.setattr(owned.native.HYV4ForCausalLM, 'process_weights_after_loading', lambda self: None)
    monkeypatch.setattr(owned.runtime, 'install_routing', lambda *a: None)
    marker = object()
    monkeypatch.setattr(owned.runtime, 'record_session', lambda model: marker)
    model.process_weights_after_loading()
    assert model.model._hcu_static_eplb_session is marker


@pytest.mark.parametrize('metadata,start,real,steps', [
    (None, True, 4, 0), ({}, False, 4, 0), ({}, True, 4, 1), ({}, True, 0, 1)])
def test_standard_recording_excludes_dummy_and_padding_but_keeps_rank_step_counts(
        metadata, start, real, steps, tmp_path, monkeypatch):
    from vllm import forward_context
    from hcu_vllm_das import static_eplb_record as record
    from hcu_vllm_das.models.hy4_standard import static as standard_static
    from hcu_vllm_das.models.hy4_standard.model import HYV4StandardModel

    model = standard_static.HYV4StandardStaticModel.__new__(standard_static.HYV4StandardStaticModel)
    torch.nn.Module.__init__(model)
    # __new__ bypasses Core's compile constructor; this fixture is the eager P.
    model.do_not_compile = True
    gate = tmp_path/'start'
    if start:
        gate.touch()
    opts = NS(record_start_file=str(gate), record_step_interval=100)
    session = record.RecordSession(model=model, cfg=NS(), options=opts,
        load=torch.zeros(1, 4, dtype=torch.int32), unpadded=[torch.tensor(0)],
        num_logical=4, num_groups=1, model_key='HYV4ForCausalLM')
    model._hcu_static_eplb_session = session
    padding = torch.arange(7) >= real
    monkeypatch.setattr(forward_context, 'get_forward_context', lambda: NS(
        attn_metadata=metadata, ubatch_slices=None, is_padding=padding))

    def router_leaf(self, input_ids, positions, *args, **kwargs):
        # Emulate only the native device counter write using its real scalar.
        session.load[0, 0].add_(session.unpadded[0])
        return input_ids

    monkeypatch.setattr(HYV4StandardModel, 'forward', router_leaf)
    ids = torch.arange(7)
    assert model(ids, torch.zeros(3, 7)) is ids
    assert session.steps == steps
    assert session.load.tolist() == [[real if steps else 0, 0, 0, 0]]


def test_core_root_postload_reaches_static_routing_and_record_session(monkeypatch):
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from hcu_vllm_das.models.hy4_standard.vl_model import HYV4VLForConditionalGeneration

    outer = HYV4VLForConditionalGeneration.__new__(HYV4VLForConditionalGeneration)
    torch.nn.Module.__init__(outer)
    language = owned.HcuHY4StaticForCausalLM.__new__(owned.HcuHY4StaticForCausalLM)
    torch.nn.Module.__init__(language)
    language.model = torch.nn.Module()
    language._hcu_static_cfg = static_config(inner=True)
    outer.language_model = language
    events = []
    monkeypatch.setattr(language, '_bind_static', lambda **kw: events.append('bind'))
    monkeypatch.setattr(owned.native.HYV4ForCausalLM, 'process_weights_after_loading',
                        lambda self: events.append('native-post'))
    monkeypatch.setattr(owned.runtime, 'install_routing', lambda *a: events.append('route'))
    marker = object()
    monkeypatch.setattr(owned.runtime, 'record_session', lambda model: marker)
    process_weights_after_loading(outer, NS(dtype=torch.bfloat16,
        quantization='hcu_hy4_ct_w4a8', word_embeddings_untied_by_checkpoint=False),
        torch.device('cpu'))
    assert events == ['native-post', 'bind', 'route']
    assert language.model._hcu_static_eplb_session is marker


def test_root_postload_preserves_default_nonstatic_target_lifecycle():
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from hcu_vllm_das.models.hy4_standard.vl_model import HYV4VLForConditionalGeneration

    outer = HYV4VLForConditionalGeneration.__new__(HYV4VLForConditionalGeneration)
    torch.nn.Module.__init__(outer)
    outer.language_model = torch.nn.Module()
    outer.language_model.process_weights_after_loading = lambda: pytest.fail('nonstatic lifecycle changed')
    process_weights_after_loading(outer, NS(dtype=torch.bfloat16,
        quantization='hcu_hy4_ct_w4a8', word_embeddings_untied_by_checkpoint=False),
        torch.device('cpu'))
