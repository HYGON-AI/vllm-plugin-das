"""CPU contracts for the model-scoped complete BoltOps fallback."""

from dataclasses import replace
from functools import update_wrapper
import inspect
from pathlib import Path
from types import CellType, CodeType, FunctionType, MappingProxyType, ModuleType, SimpleNamespace
import sys

import pytest
import torch

from test_aiter_int8_public import config
from hcu_vllm_das.moe import fused_moe_aiter as dispatch
from hcu_vllm_das.moe import int8_experts
from hcu_vllm_das.moe import minimax_int8_boltops as owner
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig


# Independent of the provider's expected types. Exercise the public dispatcher
# with the same positional order and optional tensors as the production call.
BASE_FIELDS = (
    'Tensor hidden_states', 'Tensor w1', 'Tensor w2', 'Tensor topk_weights',
    'Tensor topk_ids', 'str activation', 'bool apply_router_weight_on_input',
    'bool use_fp8_w8a8', 'bool use_int8_w8a8', 'bool use_int8_w8a16',
    'bool use_int4_w4a16', 'bool per_channel_quant', 'int global_num_experts',
    'Tensor? expert_map', 'Tensor? w1_scale', 'Tensor? w2_scale',
    'Tensor? w1_zp', 'Tensor? w2_zp', 'Tensor? a1_scale', 'Tensor? a2_scale',
    'int[]? block_shape',
)


@pytest.fixture
def discovery(monkeypatch):
    from functools import cache
    from weakref import WeakSet

    monkeypatch.setattr(owner, '_ACTIVE', WeakSet())
    monkeypatch.setattr(owner, '_VERIFIED_CACHES', {})
    monkeypatch.setattr(sys, 'meta_path', list(sys.meta_path))
    monkeypatch.setattr(owner, '_cached_discovery', cache(owner._cached_discovery.__wrapped__))
    monkeypatch.setattr(owner, '_FAILED_IDENTITY', None)
    for name in tuple(sys.modules):
        if name == 'boltops' or name.startswith('boltops.'):
            monkeypatch.delitem(sys.modules, name)


def target_config():
    parallel = replace(FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=8)
    return config(num_experts=256, num_logical_experts=256, num_local_experts=32,
                  hidden_dim=3072, intermediate_size=1536, experts_per_token=8,
                  moe_parallel_config=parallel)


def quant_config():
    return SimpleNamespace(use_int8_w8a8=True, per_act_token_quant=True,
                           w1_scale=None, w2_scale=None, w1_bias=None, w2_bias=None,
                           w1_zp=None, w2_zp=None, a1_scale=None, a2_scale=None)


@pytest.mark.parametrize('architecture,accepted', [('gfx936', True), ('gfx938', False),
                                                 ('gfx950', False)])
def test_geometry_has_a_separate_hardware_gate(architecture, accepted):
    assert owner.target_geometry(target_config(), architecture) is accepted


@pytest.mark.parametrize('field,value', [('num_experts', 512), ('num_local_experts', 128),
    ('hidden_dim', 2048), ('intermediate_size_per_partition', 512),
    ('experts_per_token', 4), ('in_dtype', torch.float16)])
def test_other_expert_geometries_keep_core(field, value):
    configuration = target_config()
    setattr(configuration, field, value)
    assert not owner.target_geometry(configuration, 'gfx936')


@pytest.mark.parametrize('field,value', [('use_ep', False), ('ep_size', 2), ('tp_size', 2),
    ('dp_size', 2), ('pcp_size', 2), ('sp_size', 2), ('enable_eplb', True)])
def test_other_topologies_keep_core(field, value):
    configuration = target_config()
    setattr(configuration.moe_parallel_config, field, value)
    assert not owner.target_geometry(configuration, 'gfx936')


def test_model_identity_and_public_rollback():
    assert owner.enabled_for_model(SimpleNamespace(model_type='minimax_m2'))
    assert not owner.enabled_for_model(SimpleNamespace(model_type='qwen3_moe'))
    assert not owner.enabled_for_model(None)
    assert not owner.enabled_for_model(SimpleNamespace(model_type='minimax_m2',
                                                       minimax_int8_boltops_fallback=False))
    with pytest.raises(ValueError, match='boolean'):
        owner.enabled_for_model(SimpleNamespace(model_type='minimax_m2',
                                                minimax_int8_boltops_fallback='false'))


@pytest.mark.parametrize('placement', ['linear', 'round_robin'])
def test_real_constructor_prepares_only_the_target_model(monkeypatch, placement):
    from vllm import config as core_config
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config

    prepared = object()
    seen = []
    monkeypatch.setattr(int8_experts, '_require_active', lambda: 'gfx936')
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda *args: 'gfx936')
    monkeypatch.setattr(owner, 'prepare', lambda: seen.append('prepare') or prepared)
    for model_type in ('qwen3_moe', 'minimax_m2'):
        monkeypatch.setattr(core_config, 'get_current_vllm_config', lambda: SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
            parallel_config=SimpleNamespace(expert_placement_strategy=placement)))
        quantization = int8_w8a8_moe_quant_config(
            w1_scale=torch.empty((32, 3072, 1), device='meta'),
            w2_scale=torch.empty((32, 3072, 1), device='meta'),
            a1_scale=None, a2_scale=None, per_act_token_quant=True)
        experts = int8_experts.HcuAiterInt8Experts(target_config(), quantization)
        assert experts._triton_fallback is (
            prepared if model_type == 'minimax_m2' and placement == 'linear' else None)
        output = torch.empty((1, 3072), dtype=torch.bfloat16, device='meta')

        def dispatch_leaf(**arguments):
            assert arguments['fallback_impl'] is experts._triton_fallback
            assert arguments['asm_only'] is True
            assert arguments['allow_ep_global_profile'] is False
            return output

        monkeypatch.setattr(dispatch, 'apply_aiter_int8_moe', dispatch_leaf)
        experts.apply(output, output, torch.empty((32, 3072, 3072), dtype=torch.int8,
                      device='meta'), torch.empty((32, 3072, 1536), dtype=torch.int8,
                      device='meta'), torch.empty((1, 8), device='meta'),
                      torch.empty((1, 8), dtype=torch.int32, device='meta'),
                      experts.moe_config.activation, 256,
                      torch.empty((256,), dtype=torch.int32, device='meta'),
                      None, None, None, None, None, False)
    assert seen == (['prepare'] if placement == 'linear' else [])


@pytest.mark.parametrize('ep_size,experts_count,hidden_dim,intermediate_size,asm_only', (
    (2, 256, 2048, 512, True),
    (4, 256, 3072, 1024, True),
    (4, 128, 4096, 1536, False),
    (8, 256, 3072, 1536, True),
    (8, 256, 4096, 2048, False),
    (8, 192, 4096, 1536, False),
))
def test_ep_profiles_preserve_dispatch_policy(monkeypatch, ep_size, experts_count,
                                             hidden_dim, intermediate_size, asm_only):
    from vllm import config as core_config
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config

    monkeypatch.setattr(int8_experts, '_require_active', lambda: 'gfx936')
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda *args: 'gfx936')
    monkeypatch.setattr(owner, 'enabled_for_model', lambda hf_config: False)
    monkeypatch.setattr(core_config, 'get_current_vllm_config', lambda: SimpleNamespace(
        model_config=SimpleNamespace(hf_config=None)))
    parallel = replace(FusedMoEParallelConfig.make_no_parallel(), use_ep=True,
                       ep_size=ep_size)
    local_experts = experts_count // ep_size
    configuration = config(
        num_experts=experts_count, num_logical_experts=experts_count,
        num_local_experts=local_experts, hidden_dim=hidden_dim,
        intermediate_size=intermediate_size, experts_per_token=8,
        moe_parallel_config=parallel,
    )
    quantization = int8_w8a8_moe_quant_config(
        w1_scale=torch.empty((local_experts, 2 * intermediate_size, 1), device='meta'),
        w2_scale=torch.empty((local_experts, hidden_dim, 1), device='meta'),
        a1_scale=None, a2_scale=None, per_act_token_quant=True,
    )
    experts = int8_experts.HcuAiterInt8Experts(configuration, quantization)
    output = torch.empty((1, hidden_dim), dtype=torch.bfloat16, device='meta')

    def dispatch_leaf(**arguments):
        assert arguments['asm_only'] is asm_only
        assert arguments['allow_ep_global_profile'] is (ep_size == 2)
        assert arguments['fallback_impl'] is None
        return output

    monkeypatch.setattr(dispatch, 'apply_aiter_int8_moe', dispatch_leaf)
    experts.apply(
        output, output,
        torch.empty((local_experts, 2 * intermediate_size, hidden_dim),
                    dtype=torch.int8, device='meta'),
        torch.empty((local_experts, hidden_dim, intermediate_size),
                    dtype=torch.int8, device='meta'),
        torch.empty((1, 8), device='meta'),
        torch.empty((1, 8), dtype=torch.int32, device='meta'),
        configuration.activation, experts_count,
        torch.empty((experts_count,), dtype=torch.int32, device='meta'),
        None, None, None, None, None, False,
    )


@pytest.mark.parametrize('reason', [None, 'controlled-prelaunch-rejection'])
def test_asm_boundary_retains_fallback_without_leaking_private_arguments(monkeypatch, reason):
    from hcu_vllm_das.moe import int8_asm

    result = torch.ones((1, 8), dtype=torch.bfloat16)
    received = []

    def fallback(**arguments):
        assert arguments['expert_map'] is mapping
        received.append('fallback')
        return result

    def native(**arguments):
        assert 'fallback_impl' not in arguments
        assert arguments['expert_map'] is mapping
        received.append('native')
        return result

    module = SimpleNamespace(MoeQuantType=SimpleNamespace(W8A8='int8'),
        get_aiter_moe_config=None, aiter_moe=lambda **kwargs: pytest.fail('unexpected vendor'))
    original_import = dispatch.import_module
    monkeypatch.setattr(dispatch, 'import_module', lambda name: module
        if name in ('aiter', 'aiter.moe') else original_import(name))
    monkeypatch.setattr(int8_asm, 'unsupported_reason', lambda *args: reason)
    monkeypatch.setattr(int8_asm, 'execute', native)
    mapping = torch.tensor([-1, 0, 1, -1], dtype=torch.int32)
    arguments = dict(hidden_states=result, w1=torch.ones((2, 8, 8), dtype=torch.int8),
        w2=torch.ones((2, 8, 4), dtype=torch.int8), topk_weights=torch.ones((1, 2)),
        topk_ids=torch.ones((1, 2), dtype=torch.int32),
        moe_config=SimpleNamespace(solution_type='asm', config={}),
        expert_map=mapping, global_num_experts=4, activation='silu',
        w1_scale=None, w2_scale=None, w1_zp=None, w2_zp=None, a1_scale=None, a2_scale=None,
        output=result, fallback_impl=fallback)
    assert dispatch._load_aiter_api().aiter_moe(**arguments) is result
    assert received == (['native'] if reason is None else ['fallback'])


def test_config_miss_preserves_canonical_arguments_and_does_not_load_core(monkeypatch):
    received = {}
    result = torch.ones((2, 8), dtype=torch.bfloat16)
    mapping = torch.tensor([-1, 0, 1, -1], dtype=torch.int32)

    def fallback(**arguments):
        received.update(arguments)
        return result

    monkeypatch.setattr(dispatch, '_load_triton_fallback', lambda: pytest.fail('Core selected'))
    monkeypatch.setattr(dispatch, '_load_aiter_api', lambda: SimpleNamespace(
        quant_type_w8a8='int8', get_config=lambda *args, **kwargs: (
            False, SimpleNamespace(solution_type=None, config=None)),
        aiter_moe=lambda **kwargs: pytest.fail('native selected on config miss')))
    hidden = torch.zeros((2, 8), dtype=torch.bfloat16)
    weight_up = torch.ones((2, 8, 8), dtype=torch.int8)
    weight_down = torch.ones((2, 8, 4), dtype=torch.int8)
    output = dispatch.apply_aiter_int8_moe(
        hidden_states=hidden, w1=weight_up, w2=weight_down,
        topk_weights=torch.ones((2, 2)), topk_ids=torch.ones((2, 2), dtype=torch.int32),
        moe_config=SimpleNamespace(num_experts=4), quant_config=quant_config(),
        activation='silu', expert_map=mapping, output_dtype=torch.bfloat16,
        asm_only=True, fallback_impl=fallback)
    assert output is result
    assert received['hidden_states'] is hidden and received['expert_map'] is mapping
    assert received['w1'] is weight_up and received['w2'] is weight_down
    assert received['use_int8_w8a8'] and received['per_channel_quant']
    assert received['global_num_experts'] == 4 and received['block_shape'] is None
    assert not received['apply_router_weight_on_input'] and not received['use_fp8_w8a8']


def test_provider_failure_propagates_without_core_retry(monkeypatch):
    monkeypatch.setattr(dispatch, '_load_triton_fallback', lambda: pytest.fail('Core retry'))

    def broken(**arguments):
        raise RuntimeError('vendor failure')

    with pytest.raises(RuntimeError, match='vendor failure'):
        dispatch._triton_fallback(hidden_states=None, w1=None, w2=None,
            topk_weights=None, topk_ids=None, activation='silu', global_num_experts=256,
            expert_map=None, quant_config=quant_config(), implementation=broken)


@pytest.mark.parametrize('fp32', [False, True])
def test_conflicting_oot_owner_only_blocks_fp32(monkeypatch, fp32):
    from vllm import config as core_config
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
    from hcu_vllm_das import int8_activation, minimax_precision

    hf = SimpleNamespace(model_type='minimax_m2', minimax_int8_boltops_fallback=False)
    monkeypatch.setattr(core_config, 'get_current_vllm_config', lambda: SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf)))
    monkeypatch.setattr(int8_experts, '_require_active', lambda: 'gfx936')
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda *args: 'gfx936')
    monkeypatch.setattr(int8_activation, '_published', SimpleNamespace(
        minimax_conflict='MoERunner'))
    monkeypatch.setattr(minimax_precision, 'enabled', lambda: fp32)
    quant = int8_w8a8_moe_quant_config(
        w1_scale=torch.empty((32, 3072, 1), device='meta'),
        w2_scale=torch.empty((32, 3072, 1), device='meta'),
        a1_scale=None, a2_scale=None, per_act_token_quant=True)
    if fp32:
        with pytest.raises(RuntimeError, match='minimax_int8_fp32_reduce.*MoERunner'):
            int8_experts.HcuAiterInt8Experts(target_config(), quant)
    else:
        assert int8_experts.HcuAiterInt8Experts(target_config(), quant)._triton_fallback is None


def _plain_entry(hidden_states, w1, w2, topk_weights, topk_ids, activation,
                 apply_router_weight_on_input, use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16,
                 use_int4_w4a16, per_channel_quant, global_num_experts, expert_map, w1_scale,
                 w2_scale, w1_zp, w2_zp, a1_scale, a2_scale, block_shape):
    raise AssertionError('signature fixture must not be called')


def test_abi_rejects_required_tail_and_disguised_generic_wrappers():
    def required(hidden_states, w1, w2, topk_weights, topk_ids, activation,
                 apply_router_weight_on_input, use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16,
                 use_int4_w4a16, per_channel_quant, global_num_experts, expert_map, w1_scale,
                 w2_scale, w1_zp, w2_zp, a1_scale, a2_scale, block_shape, output_dtype):
        pass

    def function(**arguments):
        return arguments

    owner.validate_abi(_plain_entry)
    with pytest.raises(RuntimeError, match='requires unsupported arguments'):
        owner.validate_abi(required)
    required.__signature__ = inspect.signature(_plain_entry)
    with pytest.raises(RuntimeError, match='signature override'):
        owner.validate_abi(required)
    with pytest.raises(RuntimeError, match='unsupported ABI wrapper'):
        owner.validate_abi(function)
    update_wrapper(function, _plain_entry)
    with pytest.raises(RuntimeError, match='unsupported ABI wrapper'):
        owner.validate_abi(function)
    function.__signature__ = inspect.signature(_plain_entry)
    with pytest.raises(RuntimeError, match='unsupported ABI wrapper'):
        owner.validate_abi(function)


@pytest.mark.parametrize('annotation,default,accepted', [
    (bool, True, False),
    ('bool', True, False),
    ('Optional[Unknown]', None, False),
    ('Union[bool, None]', True, True),
    ('typing.Union[None,bool]', True, True),
    ('Union[bool, float]', True, False),
    ('Union[bool, None, float]', True, False),
    ('Union[Unknown, None]', None, False),
    ('Union[get_type(), None]', None, False),
    ('get_type()', None, False),
    (bool | None, True, True),
    (inspect.Parameter.empty, True, False),
    (inspect.Parameter.empty, None, True),
])
def test_python_gating_option_requires_nullable_contract(annotation, default, accepted):
    def kernel(hidden_states, w1, w2, topk_weights, topk_ids, activation,
               apply_router_weight_on_input, use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16,
               use_int4_w4a16, per_channel_quant, global_num_experts, expert_map, w1_scale,
               w2_scale, w1_zp, w2_zp, a1_scale, a2_scale, block_shape, is_gated=default):
        pass

    if annotation is not inspect.Parameter.empty:
        kernel.__annotations__ = {'is_gated': annotation}
    if accepted:
        assert owner.validate_abi(kernel)['is_gated'] is None
    else:
        with pytest.raises(RuntimeError, match='unsupported type for is_gated'):
            owner.validate_abi(kernel)


def test_missing_provider_is_not_silently_replaced(monkeypatch):
    def unavailable(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(owner, 'import_module', unavailable)
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        owner.prepare()


@pytest.fixture
def guarded_function(monkeypatch):
    def guard_factory(torch):
        def decorator():
            device = 'cpu'
            input_is_tensor = True
            loadName = 'fused_experts_impl'
            return_non_tensor = False

            def wrapper_custom(*args, **kwargs):
                result = (getattr(torch.ops.boltops, loadName)(*args, **kwargs)
                          if input_is_tensor else torch.empty(1, device=device))
                return result[1] if return_non_tensor else result

            return wrapper_custom

        return decorator

    torch_guard = ModuleType('boltops.utility.torch_guard')
    torch_guard.torch_compile_guard = guard_factory
    original_import = owner.import_module
    monkeypatch.setattr(owner, 'import_module', lambda name: torch_guard
        if name == 'boltops.utility.torch_guard' else original_import(name))

    def nested_codes(code):
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                yield constant
                yield from nested_codes(constant)

    code, = [item for item in nested_codes(torch_guard.torch_compile_guard.__code__)
             if item.co_name == 'wrapper_custom']
    values = dict(device='cpu', input_is_tensor=True, loadName='fused_experts_impl',
                  return_non_tensor=False, torch=torch)
    function = FunctionType(code, torch_guard.__dict__, closure=tuple(
        CellType(values[name]) for name in code.co_freevars))
    return function


def test_audited_guard_uses_typed_dispatcher_schema_without_accepting_generic_kwargs(
        monkeypatch, guarded_function):
    function = guarded_function
    prefix = 'boltops::fused_experts_impl(' + ', '.join(BASE_FIELDS)
    default = SimpleNamespace(_schema=torch._C.parse_schema(prefix + ') -> Tensor'))
    monkeypatch.setattr(torch.ops, 'boltops', SimpleNamespace(
        fused_experts_impl=SimpleNamespace(default=default, overloads=lambda: ['default'])))
    owner.validate_abi(function)
    default._schema = torch._C.parse_schema(prefix + ', bool unknown=False) -> Tensor')
    with pytest.raises(RuntimeError, match='unsupported ABI'):
        owner.validate_abi(function)
    foreign = FunctionType(function.__code__, dict(function.__globals__), closure=function.__closure__)
    with pytest.raises(RuntimeError, match='unsupported ABI wrapper'):
        owner.validate_abi(foreign)


def test_prepared_owner_refuses_replacement_and_fork(monkeypatch):
    module = SimpleNamespace(fused_experts_impl=lambda hidden_states: hidden_states.clone())
    monkeypatch.setitem(sys.modules, owner._MODULE, module)
    prepared = owner.PreparedFallback(module, module.fused_experts_impl, owner.os.getpid(),
                                      MappingProxyType({}))
    hidden = torch.ones(2, 4)
    assert torch.equal(prepared(hidden_states=hidden), hidden)
    module.fused_experts_impl = lambda **kwargs: None
    with pytest.raises(RuntimeError, match='owner changed'):
        prepared(hidden_states=hidden)
    monkeypatch.setattr(module, 'fused_experts_impl', prepared.function)
    monkeypatch.setattr(owner.os, 'getpid', lambda: prepared.pid + 1)
    with pytest.raises(RuntimeError, match='owner changed'):
        prepared(hidden_states=hidden)


@pytest.mark.parametrize('result', [
    None, torch.ones(4), torch.ones(1, 4), torch.ones(2, 4, dtype=torch.float16),
    torch.empty(2, 4, device='meta'),
], ids=['non_tensor', 'vector', 'one_token', 'dtype', 'device'])
def test_boltops_rejects_incompatible_output_before_copy(monkeypatch, result):
    module = SimpleNamespace(fused_experts_impl=lambda **kwargs: result)
    monkeypatch.setitem(sys.modules, owner._MODULE, module)
    prepared = owner.PreparedFallback(module, module.fused_experts_impl, owner.os.getpid(),
                                      MappingProxyType({}))
    with pytest.raises(RuntimeError, match='BoltOps.*output'):
        prepared(hidden_states=torch.ones(2, 4))


def test_optional_source_identity_includes_kernel_and_tuning_bytes(monkeypatch, tmp_path, discovery):
    root = tmp_path / 'boltops'
    root.mkdir()
    for filename in ('__init__.py', 'kernel.py', 'library.so', 'tuning.json',
                     'sorting.cu', 'sorting.h', 'ignored.pyc'):
        (root / filename).write_bytes(b'fixture')
    monkeypatch.setattr(owner, 'find_spec', lambda name: SimpleNamespace(
        submodule_search_locations=[str(root)]))
    files = owner.identity_files()
    assert set(files) == {'boltops/__init__.py', 'boltops/kernel.py',
                          'boltops/library.so', 'boltops/tuning.json',
                          'boltops/sorting.cu', 'boltops/sorting.h'}
    from hcu_vllm_das.moe.int8_identity import FrozenFiles

    native = tmp_path / 'native.co'
    native.write_bytes(b'native')
    base = FrozenFiles.capture({'native': native})
    frozen = owner.include_optional_identity(base)
    assert frozen.digest != base.digest
    frozen.validate()
    (root / 'kernel.py').write_text('changed')
    frozen.validate()  # AITER alone remains healthy, with the original compile key.
    assert owner.include_optional_identity(base).digest == frozen.digest
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        owner.prepare()
    owner._cached_discovery.cache_clear()
    refreshed = owner.include_optional_identity(base)
    assert refreshed.digest != frozen.digest
    refreshed.validate()
    native.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='files changed'):
        refreshed.validate()


def _deny_listing(monkeypatch, directory):
    scandir = owner.os.scandir

    def checked(path):
        if not isinstance(path, int) and Path(path) == directory:
            raise PermissionError('cannot enumerate tuning files')
        return scandir(path)

    monkeypatch.setattr(owner.os, 'scandir', checked)


@pytest.mark.parametrize('failure', ['scan', 'subdirectory', 'read', 'validate'])
def test_unreadable_optional_package_never_enters_compile_identity(
        monkeypatch, tmp_path, discovery, failure):
    from hcu_vllm_das.moe.int8_identity import FrozenFiles

    native = tmp_path / 'native.co'
    native.write_bytes(b'native')
    base = FrozenFiles.capture({'native': native})
    root = tmp_path / 'boltops'
    root.mkdir()
    (root / '__init__.py').touch()
    tuning = root / 'configs' / 'other_model.csv'
    tuning.parent.mkdir()
    tuning.write_bytes(b'fixture')
    monkeypatch.syspath_prepend(str(tmp_path))
    original_open = Path.open

    def checked_open(path, *args, **kwargs):
        if path == tuning:
            raise PermissionError('unreadable optional CSV')
        return original_open(path, *args, **kwargs)

    def refuse(*args):
        raise RuntimeError('unstable optional package')

    with monkeypatch.context() as fault:
        if failure == 'scan':
            fault.setattr(owner, '_package_root', refuse)
        elif failure == 'subdirectory':
            _deny_listing(fault, tuning.parent)
            assert tuning.read_bytes() == b'fixture'
        elif failure == 'read':
            fault.setattr(Path, 'open', checked_open)
        else:
            fault.setattr(FrozenFiles, 'validate', refuse)
        assert owner.include_optional_identity(base) is base
    # Recovering the file after registration cannot enable an untracked entry.
    assert owner.include_optional_identity(base) is base
    assert not owner.identity_files()
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        owner.prepare()
    base.validate()
    native.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='files changed'):
        base.validate()


@pytest.mark.parametrize('preloaded', [owner._MODULE, 'boltops.utility.torch_guard', 'boltops'])
def test_preloaded_code_cannot_claim_new_disk_identity(monkeypatch, tmp_path, discovery, preloaded):
    from importlib import import_module
    from unittest.mock import patch
    from hcu_vllm_das.moe.int8_identity import FrozenFiles

    native = tmp_path / 'native.co'
    native.write_bytes(b'native')
    base = FrozenFiles.capture({'native': native})
    root = tmp_path / 'boltops'
    root.mkdir()
    source = root / '__init__.py'
    source.touch()
    if preloaded != 'boltops':
        source = tmp_path.joinpath(*preloaded.split('.')).with_suffix('.py')
        source.parent.mkdir(parents=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    with patch.dict(sys.modules):
        source.write_text('def scale(x): return x * 2\n')
        cached = import_module(preloaded)
        source.write_text('def scale(x): return x * 3\n')
        assert Path(cached.__file__) == source and import_module(preloaded).scale(1) == 2
        if preloaded != 'boltops':
            # A cached child can outlive its parent package.
            del sys.modules['boltops']
        assert owner.include_optional_identity(base) is base
        assert sys.modules[preloaded] is cached
    # Removing the stale modules cannot retroactively change the compile key.
    assert owner.include_optional_identity(base) is base
    assert not owner.identity_files()
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        owner.prepare()
    base.validate()
    assert owner.active_identity_healthy()


@pytest.mark.parametrize('layout', ['missing', 'module', 'namespace'])
def test_unsupported_layout_only_blocks_selected_fallback(monkeypatch, tmp_path, discovery, layout):
    from vllm import config as core_config
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config

    if layout == 'module':
        (tmp_path / 'boltops.py').write_text('raise AssertionError("unexpected import")')
    elif layout == 'namespace':
        for directory in ('first', 'second'):
            (tmp_path / directory / 'boltops').mkdir(parents=True)
    paths = [str(tmp_path), str(tmp_path / 'first'), str(tmp_path / 'second')]
    with monkeypatch.context() as isolated:
        isolated.setattr(sys, 'path', paths)
        assert owner.identity_files() == {}
    monkeypatch.setattr(int8_experts, '_require_active', lambda: 'gfx936')
    monkeypatch.setattr(int8_experts, '_device_architecture', lambda *args: 'gfx936')
    hf_config = SimpleNamespace(model_type='qwen3_moe')
    monkeypatch.setattr(core_config, 'get_current_vllm_config', lambda: SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(expert_placement_strategy='linear')))
    quantization = int8_w8a8_moe_quant_config(
        w1_scale=torch.empty((32, 3072, 1), device='meta'),
        w2_scale=torch.empty((32, 3072, 1), device='meta'),
        a1_scale=None, a2_scale=None, per_act_token_quant=True)

    def construct():
        return int8_experts.HcuAiterInt8Experts(target_config(), quantization)

    assert construct()._triton_fallback is None
    hf_config.model_type = 'minimax_m2'
    with monkeypatch.context() as disabled:
        disabled.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
        assert construct()._triton_fallback is None
        hf_config.minimax_int8_boltops_fallback = True
        assert construct()._triton_fallback is None
    hf_config.minimax_int8_boltops_fallback = False
    assert construct()._triton_fallback is None
    hf_config.minimax_int8_boltops_fallback = True
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        construct()


def test_master_off_skips_optional_identity(monkeypatch, discovery):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', ' OFF ')
    monkeypatch.setattr(owner, '_capture_package', lambda: pytest.fail('unexpected BoltOps probe'))
    base = object()
    assert owner.include_optional_identity(base) is base
    assert not owner.identity_files()


def _mock_entry_import(monkeypatch, module):
    # Populate the cache at the guarded import boundary, just like Python.
    original = owner.import_module

    def load(name):
        if name == owner._MODULE:
            monkeypatch.setitem(sys.modules, name, module)
            return module
        return original(name)

    monkeypatch.setattr(owner, 'import_module', load)


@pytest.mark.parametrize('guarded', [False, True, 'deferred', 'union'])
def test_vendor_defaults_cannot_mutate_scale_or_uncombine(monkeypatch, tmp_path, discovery,
                                                         guarded_function, guarded):
    from test_minimax_boltops_fallback_hcu import _vendor_reference

    root = tmp_path / 'boltops'
    root.mkdir()
    (root / '__init__.py').touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    module = ModuleType(owner._MODULE)
    module.__file__ = str(root / 'kernel.py')
    (root / 'kernel.py').touch()
    assert owner.identity_files()
    _mock_entry_import(monkeypatch, module)

    calls = []

    def kernel(hidden_states, w1, w2, topk_weights, topk_ids, activation,
               apply_router_weight_on_input, use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16,
               use_int4_w4a16, per_channel_quant, global_num_experts, expert_map, w1_scale,
               w2_scale, w1_zp, w2_zp, a1_scale, a2_scale, block_shape, inplace=True,
               no_combine=True, routed_scaling_factor=2.0,
               is_gated=True if guarded else None, gemm1_limit=1.0 if guarded else None):
        arguments = locals()
        calls.append({name: arguments[name] for name in owner._ARGUMENTS})
        if isinstance(guarded, str):
            assert is_gated is None and gemm1_limit is None
        if inplace:
            hidden_states.zero_()
        weighted = hidden_states[:, None, :] * topk_weights[:, :, None]
        return (weighted if no_combine else weighted.sum(1)) * routed_scaling_factor

    if guarded is True:
        fields = ', '.join(BASE_FIELDS)
        schema = torch._C.parse_schema('boltops::fused_experts_impl(' + fields +
            ', bool inplace=True, bool no_combine=True, float routed_scaling_factor=2.) -> Tensor')
        kernel.default = SimpleNamespace(_schema=schema)
        kernel.overloads = lambda: ['default']
        monkeypatch.setattr(torch.ops, 'boltops', SimpleNamespace(fused_experts_impl=kernel))
        module.fused_experts_impl = guarded_function
    else:
        annotations = {'inplace': 'bool', 'no_combine': 'bool',
                       'routed_scaling_factor': 'float', 'is_gated': 'bool | None',
                       'gemm1_limit': 'Optional[float]'}
        if guarded == 'union':
            annotations.update(is_gated='Union[None, bool]',
                               gemm1_limit='typing.Union[float, None]')
        if isinstance(guarded, str):
            kernel.__annotations__ = annotations
        module.fused_experts_impl = kernel
    prepared = owner.prepare()
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    original = hidden.clone()
    weights = torch.tensor([[.25, .5], [.125, .25]])
    inputs = dict(hidden_states=hidden, w1=torch.ones(1), w2=torch.zeros(1),
                  topk_weights=weights, topk_ids=torch.tensor([[0, 1], [1, 0]]),
                  expert_map=torch.arange(256, dtype=torch.int32))
    quant = quant_config()
    quant.w1_scale, quant.w2_scale = torch.tensor([.5]), torch.tensor([.25])
    output = dispatch._triton_fallback(**inputs, activation='silu', global_num_experts=256,
                                      quant_config=quant, implementation=prepared)
    eager = _vendor_reference(prepared, **inputs, w1_scale=quant.w1_scale, w2_scale=quant.w2_scale)
    production, reference = calls
    for name in ('hidden_states', 'topk_weights', 'topk_ids', 'expert_map'):
        live, private = production.pop(name), reference.pop(name)
        assert torch.equal(live, private) and live.data_ptr() != private.data_ptr()
    assert production == reference
    assert torch.equal(eager, output)
    assert torch.equal(hidden, original)
    assert output.shape == hidden.shape
    assert torch.equal(output, original * weights.sum(1, keepdim=True))


@pytest.fixture
def dispatcher_module(monkeypatch, tmp_path, discovery, guarded_function):
    root = tmp_path / 'boltops'
    root.mkdir()
    (root / '__init__.py').touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    module = ModuleType(owner._MODULE)
    module.__file__ = str(root / 'kernel.py')
    (root / 'kernel.py').touch()
    module.fused_experts_impl = guarded_function
    assert owner.identity_files()
    _mock_entry_import(monkeypatch, module)
    return module


@pytest.mark.parametrize('other_first', [True, False])
def test_guard_refuses_overloaded_packet_in_either_order(dispatcher_module, other_first):
    fields = ', '.join(BASE_FIELDS)
    schemas = ['fused_experts_impl(' + fields + ') -> Tensor',
               'fused_experts_impl.other(' + fields.replace(
                   'int global_num_experts', 'bool global_num_experts') + ') -> Tensor']
    with torch.library._scoped_library('boltops', 'FRAGMENT') as library:
        for schema in reversed(schemas) if other_first else schemas:
            library.define(schema)
        with pytest.raises(RuntimeError, match='default overload'):
            owner.prepare()


def test_guard_refuses_overload_added_after_prepare(dispatcher_module):
    fields = ', '.join(BASE_FIELDS)
    with torch.library._scoped_library('boltops', 'FRAGMENT') as library:
        library.define('fused_experts_impl(' + fields + ') -> Tensor')
        prepared = owner.prepare()
        other = fields.replace('int global_num_experts', 'bool global_num_experts')
        library.define('fused_experts_impl.other(' + other + ') -> Tensor')
        with pytest.raises(RuntimeError, match='default overload'):
            prepared()


@pytest.mark.parametrize('change', ['replace', 'remove', 'add', 'subdirectory'])
def test_active_package_drift_is_scoped_to_live_fallback(
        dispatcher_module, tmp_path, monkeypatch, change):
    from vllm import envs
    from vllm.config.utils import normalize_value
    from hcu_vllm_das import int8_activation as activation
    from hcu_vllm_das.moe.int8_identity import FrozenFiles

    native = tmp_path / 'native.co'
    native.write_bytes(b'native')
    directory = tmp_path / 'boltops' / 'configs'
    directory.mkdir()
    base = owner.include_optional_identity(FrozenFiles.capture({'native': native}))
    monkeypatch.setattr(activation, '_published', SimpleNamespace(
        identity=base, architecture='gfx936', minimax_conflict=None))
    monkeypatch.setattr(activation, '_failure', False)
    monkeypatch.setattr(activation, 'require_published', lambda: 'gfx936')
    monkeypatch.setattr(envs, 'environment_variables', {activation.FACTOR: activation.compile_factor})
    dispatcher_module.fused_experts_impl = _plain_entry
    prepared = owner.prepare()
    other_layer = owner.prepare()
    factor = activation.compile_factor()
    assert envs.compile_factors()[activation.FACTOR] == normalize_value(factor)
    kernel = tmp_path / 'boltops' / 'kernel.py'
    helper = kernel.with_name('tuning.py')
    if change == 'add':
        helper.write_text('scale = 3')
    elif change == 'subdirectory':
        # An unreadable empty directory would leave the same visible file list.
        _deny_listing(monkeypatch, directory)
    elif change == 'replace':
        kernel.write_bytes(b'changed')
    else:
        kernel.unlink()
    # Core catches getter exceptions and silently drops that cache factor.
    invalid = factor + ':boltops-invalid'
    assert envs.compile_factors()[activation.FACTOR] == normalize_value(invalid)
    helper.unlink(missing_ok=True)
    kernel.write_bytes(b'')  # Restoring the bytes cannot clear a live failure.
    assert activation.compile_factor() == invalid
    with pytest.raises(RuntimeError, match='BoltOps identity check failed'):
        prepared()
    with pytest.raises(RuntimeError, match='BoltOps identity check failed'):
        other_layer()
    with pytest.raises(RuntimeError, match='BoltOps identity check failed'):
        owner.prepare()
    assert not activation._failure
    del prepared, other_layer
    assert activation.compile_factor() == factor
    with pytest.raises(RuntimeError, match='BoltOps identity check failed'):
        owner.prepare()


@pytest.mark.parametrize('metadata', ['wraps', 'signature'])
@pytest.mark.parametrize('expert_type,result', [('bool', 'Tensor'), ('int', 'bool'),
                                                ('int', 'Tensor')])
def test_decorated_guard_checks_real_dispatcher(dispatcher_module, guarded_function,
                                                metadata, expert_type, result):
    if metadata == 'wraps':
        update_wrapper(guarded_function, _plain_entry)
    else:
        guarded_function.__signature__ = inspect.signature(_plain_entry)
    assert inspect.signature(guarded_function) == inspect.signature(_plain_entry)
    fields = [field.replace('int global_num_experts', expert_type + ' global_num_experts')
              for field in BASE_FIELDS]
    with torch.library._scoped_library('boltops', 'FRAGMENT') as library:
        library.define('fused_experts_impl(' + ', '.join(fields) + ') -> ' + result)
        if expert_type == 'bool':
            with pytest.raises(RuntimeError, match='unsupported type for global_num_experts'):
                owner.prepare()
        elif result == 'bool':
            with pytest.raises(RuntimeError, match='single Tensor'):
                owner.prepare()
        else:
            assert owner.prepare().function is guarded_function


@pytest.mark.parametrize('field,actual', [
    ('activation', 'int'), ('global_num_experts', 'bool'),
    ('global_num_experts', 'ScalarType'), ('use_int8_w8a8', 'int'),
    ('apply_router_weight_on_input', 'float'), ('topk_ids', 'int[]'),
    ('expert_map', 'bool?'), ('w1_scale', 'float?'), ('w2_scale', 'Any'),
    ('a1_scale', 'Tensor'), ('a2_scale', 'Tensor'),
    ('w1_zp', 'Tensor'), ('w2_zp', 'Tensor'),
    ('block_shape', 'int[]'), ('block_shape', 'bool[]?'),
])
def test_dispatcher_base_drift_refused_during_prepare(dispatcher_module, field, actual):
    fields = {name: kind for kind, name in (item.split() for item in BASE_FIELDS)}
    expected = fields[field]
    fields[field] = actual
    signature = ', '.join(f'{kind} {name}' for name, kind in fields.items())
    calls = []
    with torch.library._scoped_library('boltops', 'FRAGMENT') as library:
        library.define(f'fused_experts_impl({signature}) -> Tensor')
        library.impl('fused_experts_impl', lambda *args: calls.append(args), 'CPU')
        with pytest.raises(RuntimeError, match='unsupported type for ' + field) as error:
            owner.prepare()
        assert f'expected {expected.rstrip("?")}' in str(error.value)
        assert str(error.value).endswith(f'got {actual}')
        assert not calls


@pytest.mark.parametrize('returns', ['bool', 'Tensor?', '(Tensor, Tensor)'])
def test_dispatcher_rejects_incompatible_result_before_launch(dispatcher_module, returns):
    with torch.library._scoped_library('boltops', 'FRAGMENT') as library:
        library.define('fused_experts_impl(' + ', '.join(BASE_FIELDS) + ') -> ' + returns)
        with pytest.raises(RuntimeError, match='single Tensor'):
            owner.prepare()


@pytest.mark.parametrize('declaration,refused', [
    ('bool is_gated=True', 'is_gated'),
    ('float gemm1_limit=0.', 'gemm1_limit'),
    ('float? gemm1_limit=None', None),
    ('bool routed_scaling_factor=True', 'routed_scaling_factor'),
])
def test_dispatcher_checks_pinned_types_before_fallback(dispatcher_module, declaration, refused):
    received = []

    def kernel(*args):
        names = [item.split()[1] for item in BASE_FIELDS] + ['gemm1_limit']
        received.append(dict(zip(names, args)))
        return args[0].clone()

    with torch.library._scoped_library('boltops', 'FRAGMENT') as library:
        library.define('fused_experts_impl(' + ', '.join([*BASE_FIELDS, declaration]) + ') -> Tensor')
        library.impl('fused_experts_impl', kernel, 'CPU')
        if refused:
            with pytest.raises(RuntimeError, match='unsupported type for ' + refused):
                owner.prepare()
            assert not received
            return
        prepared = owner.prepare()
        hidden = torch.ones(2, 4)
        quant = quant_config()
        quant.w1_scale, quant.w2_scale = torch.ones(1), torch.ones(1)
        output = dispatch._triton_fallback(
            hidden_states=hidden, w1=torch.ones(1, dtype=torch.int8),
            w2=torch.ones(1, dtype=torch.int8), topk_weights=torch.ones(2, 1),
            topk_ids=torch.zeros(2, 1, dtype=torch.int32), activation='silu',
            global_num_experts=256, expert_map=torch.arange(256, dtype=torch.int32),
            quant_config=quant, implementation=prepared,
        )
        call, = received
        assert call['global_num_experts'] == 256 and call['activation'] == 'silu'
        assert call['use_int8_w8a8'] is True and call['per_channel_quant'] is True
        assert call['block_shape'] is None and call.get('gemm1_limit') is None
        assert torch.equal(output, hidden)


def test_late_install_cannot_bypass_missing_identity(monkeypatch, tmp_path, discovery):
    with monkeypatch.context() as isolated:
        isolated.setattr(sys, 'path', [str(tmp_path)])
        assert not owner.identity_files()
    root = tmp_path / 'boltops'
    root.mkdir()
    (root / '__init__.py').write_text('raise AssertionError("unexpected import")')
    monkeypatch.syspath_prepend(str(tmp_path))
    assert owner._package_root() == root
    with pytest.raises(RuntimeError, match='at INT8 registration'):
        owner.prepare()


def test_prepare_rejects_new_package_or_untracked_entry(monkeypatch, tmp_path, discovery):
    root = tmp_path / 'boltops'
    root.mkdir()
    (root / '__init__.py').touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    assert owner.identity_files()
    module = ModuleType(owner._MODULE)
    module.__file__ = str(root / 'late.py')
    (root / 'late.py').touch()
    monkeypatch.setitem(sys.modules, owner._MODULE, module)
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        owner.prepare()
    other = tmp_path / 'other' / 'boltops'
    other.mkdir(parents=True)
    (other / '__init__.py').touch()
    monkeypatch.syspath_prepend(str(other.parent))
    with pytest.raises(RuntimeError, match='package changed'):
        owner.prepare()


@pytest.mark.parametrize('name', ['tuning.py', 'plan.csv', 'kernel.so'])
def test_new_dependency_refused_before_import(dispatcher_module, tmp_path, monkeypatch, name):
    root = tmp_path / 'boltops'
    assert owner.identity_files()
    (root / 'extra').mkdir()
    (root / 'extra' / name).touch()
    monkeypatch.setattr(owner, 'import_module', lambda _: pytest.fail('imported changed package'))
    with pytest.raises(RuntimeError, match='requires.*BoltOps') as failure:
        owner.prepare()
    assert 'file list changed' in str(failure.value.__cause__)


@pytest.mark.parametrize('location', ['entry', 'helper', 'package'])
@pytest.mark.parametrize('cache', ['stale_timestamp', 'stale_unchecked_hash', 'valid', 'expired'])
def test_cached_boltops_code_matches_frozen_source(
        tmp_path, monkeypatch, discovery, location, cache):
    import os
    import py_compile
    from unittest.mock import patch

    root = tmp_path / 'boltops'
    directory = root / 'fused_moe' / 'triton'
    directory.mkdir(parents=True)
    for path in (root, directory.parent, directory):
        (path / '__init__.py').touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = directory / 'fused_moe.py'
    source = {'entry': entry, 'helper': root / 'helper.py',
              'package': root / '__init__.py'}[location]
    header = {'entry': '', 'helper': 'from boltops.helper import scale\n',
              'package': 'from boltops import scale\n'}[location]
    entry.write_text(header + f'def fused_experts_impl{inspect.signature(_plain_entry)}:\n'
                     '    return scale(hidden_states)\n')
    code = (entry.read_text() if source == entry else '') + 'def scale(x): return x * 3\n'
    source.write_text(code if cache == 'valid' else code.replace('* 3', '* 2'))
    before = source.stat()
    mode = (py_compile.PycInvalidationMode.UNCHECKED_HASH if cache == 'stale_unchecked_hash'
            else py_compile.PycInvalidationMode.TIMESTAMP)
    pyc = Path(py_compile.compile(str(source), doraise=True, invalidation_mode=mode))
    original = pyc.read_bytes()
    source.write_text(code)
    assert source.stat().st_size == before.st_size
    mtime = before.st_mtime_ns + (2_000_000_000 if cache == 'expired' else 0)
    os.utime(source, ns=(before.st_atime_ns, mtime))

    with patch.dict(sys.modules):
        assert owner.identity_files()
        if cache.startswith('stale'):
            with pytest.raises(RuntimeError, match='BoltOps.*bytecode'):
                owner.prepare()
            assert 'boltops' not in sys.modules and pyc.read_bytes() == original
            assert owner.active_identity_healthy()
        else:
            prepared = owner.prepare()
            args = dict.fromkeys(inspect.signature(_plain_entry).parameters)
            args['hidden_states'] = torch.tensor([1., 2.])
            assert prepared(**args).tolist() == [3., 6.]
            assert owner.prepare().function is prepared.function


@pytest.fixture
def lazy_package(monkeypatch, tmp_path, discovery):
    from unittest.mock import patch

    root = tmp_path / 'boltops'
    directory = root / 'fused_moe' / 'triton'
    directory.mkdir(parents=True)
    for path in (root, directory.parent, directory):
        (path / '__init__.py').touch()
    (directory / 'fused_moe.py').write_text(
        f'def fused_experts_impl{inspect.signature(_plain_entry)}:\n'
        '    from boltops.helper import scale\n'
        '    return scale(hidden_states)\n')
    helper = root / 'helper.py'
    helper.write_text('def scale(x): return x * 2\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    with patch.dict(sys.modules):
        yield helper


@pytest.mark.parametrize('cached', ['boltops', 'boltops.helper', owner._MODULE])
def test_import_between_discovery_and_first_bind_is_refused(lazy_package, monkeypatch, cached):
    from importlib import import_module

    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    assert owner.identity_files()
    original = lazy_package.read_bytes()
    lazy_package.write_text('def scale(x): return x * 3\n')
    module = import_module(cached)
    lazy_package.write_bytes(original)
    if cached == 'boltops.helper':
        assert module.scale(2) == 6
        # A consumer may have dropped just the parent package.
        del sys.modules['boltops']
    with pytest.raises(RuntimeError, match='already imported'):
        owner.prepare()
    assert sys.modules[cached] is module
    assert owner.active_identity_healthy()


def test_initial_import_and_two_layers_share_verified_source(lazy_package, monkeypatch):
    root = lazy_package.parent
    entry = root / 'fused_moe' / 'triton' / 'fused_moe.py'
    entry.write_text('from boltops.helper import scale\n' + entry.read_text())
    assert owner.identity_files()
    first = owner.prepare()
    for name in ('boltops', 'boltops.helper', owner._MODULE):
        assert isinstance(sys.modules[name].__loader__, owner._FrozenSourceLoader)
    second = owner.prepare()
    assert first.module is second.module and first.function is second.function
    args = dict.fromkeys(inspect.signature(_plain_entry).parameters)
    args['hidden_states'] = torch.tensor([1., 2.])
    assert first(**args).tolist() == second(**args).tolist() == [2., 4.]
    monkeypatch.setitem(sys.modules, owner._MODULE, ModuleType(owner._MODULE))
    with pytest.raises(RuntimeError, match='owner changed'):
        owner.prepare()


@pytest.mark.parametrize("arch,master,verified", [
    ("gfx936", "1", True), ("gfx936", "0", False), ("gfx938", "1", False),
])
def test_gdn_preflight_before_int8_registration(
    lazy_package, monkeypatch, arch, master, verified,
):
    from hcu_adapter.bridges import vllm as bridge
    from hcu_vllm_das import gdn_backend

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: SimpleNamespace(
        detected=True, architecture=arch,
    ))
    root = lazy_package.parent
    (root / "__init__.py").write_text("from . import _version\n")
    (root / "_version.py").write_text("version = 'test'\n")
    (root / "fla").mkdir()
    (root / "fla" / "__init__.py").touch()
    # Real BoltOps defers importing its Triton utilities until __getattr__.
    (root / "fla" / "gdn.py").write_text(
        "def __getattr__(name):\n"
        "    if name == 'chunk_fwd_o':\n"
        "        from boltops import helper\n"
        "    raise AttributeError(name)\n"
    )
    # A missing optional kernel is a normal fallback, but importing its
    # parent package must not poison the subsequent MiniMax binding.
    gdn_backend.preflight_vendor_abis(["chunk_fwd_o"], backend=gdn_backend.BOLTOPS)
    for name in ("boltops._version", "boltops.helper"):
        loader = sys.modules[name].__loader__
        assert isinstance(loader, owner._FrozenSourceLoader) is verified
    assert owner._LAZY_IMPORTS not in sys.meta_path
    if verified:
        assert owner.prepare() is not None
    else:
        assert owner._cached_discovery.cache_info().currsize == 0


def test_verified_imports_share_cold_discovery(lazy_package, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    guard = owner._LazyImports()
    monkeypatch.setattr(owner, '_LAZY_IMPORTS', guard)
    initial = list(sys.meta_path)
    capture = owner._capture_package
    lock = owner._DISCOVERY_LOCK
    capturing, contending = Event(), Event()
    overlapping = Barrier(2, timeout=10)
    captures = []

    class ObservedLock:
        def __enter__(self):
            if capturing.is_set():
                contending.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def paused_capture():
        capturing.set()
        assert contending.wait(10)
        result = capture()
        captures.append(result[2])
        return result

    def enter():
        with owner.verified_imports():
            overlapping.wait()
            assert guard.users == 2 and sys.meta_path.count(guard) == 1
            identity = guard.binding
            overlapping.wait()
            return identity

    monkeypatch.setattr(owner, '_DISCOVERY_LOCK', ObservedLock())
    monkeypatch.setattr(owner, '_capture_package', paused_capture)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(enter)
        assert capturing.wait(10)
        second = pool.submit(enter)
        identity = first.result(timeout=15)
        assert identity is not None and second.result(timeout=15) is identity
    assert len(captures) == 1 and captures[0] is identity
    assert guard.binding is None and guard.users == 0 and sys.meta_path == initial


@pytest.mark.parametrize('installed', [False, True])
def test_verified_imports_interleaved_exit(monkeypatch, discovery, installed):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    guard = owner._LazyImports()
    monkeypatch.setattr(owner, '_LAZY_IMPORTS', guard)
    initial = [object(), guard] if installed else [object()]
    path = initial.copy()
    monkeypatch.setattr(owner, 'sys', SimpleNamespace(meta_path=path))
    identity = object()
    entered, exited = Event(), Event()

    def second():
        with owner._verified_imports(identity):
            entered.set()
            assert exited.wait(10)
            assert path.count(guard) == 1 and guard.binding is identity

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with owner._verified_imports(identity):
                other = pool.submit(second)
                assert entered.wait(10)
        finally:
            exited.set()
        other.result(timeout=10)
    assert path == initial and guard.binding is None


def test_verified_imports_rejects_conflicting_identity(monkeypatch, discovery):
    guard = owner._LazyImports()
    monkeypatch.setattr(owner, '_LAZY_IMPORTS', guard)
    identity = object()
    with owner._verified_imports(identity):
        with pytest.raises(RuntimeError, match='conflicting BoltOps'):
            with owner._verified_imports(object()):
                pytest.fail('accepted a different package')
        with pytest.raises(ValueError):
            with owner._verified_imports(identity):
                raise ValueError
        assert guard.binding is identity and sys.meta_path.count(guard) == 1
        monkeypatch.setattr(owner, '_live_identity', lambda: identity)
    assert guard.binding is None and sys.meta_path.count(guard) == 1
    with pytest.raises(RuntimeError, match='conflicting BoltOps'):
        with owner._verified_imports(object()):
            pytest.fail('replaced a live package')
    assert guard.binding is None and sys.meta_path.count(guard) == 1


def test_registration_import_verifies_vendor_modules_before_prepare(lazy_package):
    from importlib import import_module

    entry = lazy_package.parent / 'fused_moe' / 'triton' / 'fused_moe.py'
    entry.write_text('from boltops.helper import scale\n' + entry.read_text())
    with owner.verified_imports():
        helper = import_module('boltops.helper')
        assert owner._LAZY_IMPORTS in sys.meta_path
        assert owner._LAZY_IMPORTS.binding is not None
    assert owner._LAZY_IMPORTS.binding is None
    assert owner._LAZY_IMPORTS not in sys.meta_path
    assert isinstance(helper.__loader__, owner._FrozenSourceLoader)
    assert helper.scale(2) == 4
    prepared = owner.prepare()
    args = dict.fromkeys(inspect.signature(_plain_entry).parameters)
    args['hidden_states'] = torch.tensor([1., 2.])
    assert prepared(**args).tolist() == [2., 4.]


def test_registration_import_rejects_changed_vendor_source(lazy_package):
    from importlib import import_module

    assert owner.identity_files()
    original = lazy_package.read_bytes()
    with owner.verified_imports():
        lazy_package.write_text('def scale(x): return x * 3\n')
        with pytest.raises(RuntimeError, match='source changed or was not registered'):
            import_module('boltops.helper')
        assert 'boltops.helper' not in sys.modules
    lazy_package.write_bytes(original)


def test_registration_imports_leave_guard_unarmed_without_provider(monkeypatch, discovery):
    monkeypatch.setattr(owner, 'find_spec', lambda name: None)
    assert not owner.identity_files()
    with owner.verified_imports():
        assert owner._LAZY_IMPORTS not in sys.meta_path
        assert owner._LAZY_IMPORTS.binding is None
    assert owner._LAZY_IMPORTS not in sys.meta_path
    assert not owner.identity_files()


@pytest.mark.parametrize('architecture,guarded', [('gfx936', True), ('gfx938', False)])
def test_identity_registration_guards_boltops_before_asm_import(
        monkeypatch, architecture, guarded):
    from contextlib import contextmanager
    from hcu_vllm_das import int8_activation as activation
    from hcu_vllm_das.moe import minimax_int8_boltops as bolt

    monkeypatch.delitem(sys.modules, 'aiter.fused_moe_asm_wna16', raising=False)
    events = []

    @contextmanager
    def guard():
        events.append('enter')
        try:
            yield
        finally:
            events.append('exit')

    monkeypatch.setattr(bolt, 'verified_imports', guard)
    chip = SimpleNamespace(get_gfx=lambda: architecture)

    def load(name):
        events.append(name)
        if name == activation._CHIP_INFO:
            return chip
        raise RuntimeError('stop at asm import')

    monkeypatch.setattr(activation, 'import_module', load)
    with pytest.raises(RuntimeError, match='stop at asm import'):
        activation._prepare_identity(SimpleNamespace(), SimpleNamespace(), architecture)
    assert events == (['aiter.jit.utils.chip_info', 'enter',
                       'aiter.fused_moe_asm_wna16', 'exit'] if guarded else
                      ['aiter.jit.utils.chip_info', 'aiter.fused_moe_asm_wna16'])


@pytest.mark.parametrize('namespace', [False, True])
def test_inactive_verified_package_can_bind_again(lazy_package, namespace):
    import gc

    if namespace:
        (lazy_package.parent / 'fused_moe' / 'triton' / '__init__.py').unlink()
    first = owner.prepare()
    module = first.module
    args = dict.fromkeys(inspect.signature(_plain_entry).parameters)
    args['hidden_states'] = torch.tensor([1., 2.])
    assert first(**args).tolist() == [2., 4.]
    del first
    gc.collect()
    assert owner._live_identity() is None
    second = owner.prepare()
    assert second.module is module
    assert second(**args).tolist() == [2., 4.]


@pytest.mark.parametrize('change', ['path', 'module', 'preloaded'])
def test_namespace_rebind_rejects_unverified_owners(lazy_package, monkeypatch, change):
    import gc
    from importlib import import_module

    name = 'boltops.fused_moe.triton'
    (lazy_package.parent / 'fused_moe' / 'triton' / '__init__.py').unlink()
    assert owner.identity_files()
    if change == 'preloaded':
        import_module(name)
    else:
        prepared = owner.prepare()
        del prepared
        gc.collect()
        namespace = sys.modules[name]
        if change == 'path':
            monkeypatch.setattr(namespace, '__path__', [str(lazy_package.parent)])
        else:
            replacement = ModuleType(name)
            replacement.__dict__.update(vars(namespace))
            monkeypatch.setitem(sys.modules, name, replacement)
    with pytest.raises(RuntimeError, match='already imported'):
        owner.prepare()


def test_first_bind_rechecks_helper_source_and_restores_finder(lazy_package, monkeypatch):
    entry = lazy_package.parent / 'fused_moe' / 'triton' / 'fused_moe.py'
    entry.write_text('from boltops.helper import scale\n' + entry.read_text())
    assert owner.identity_files()
    original = owner.import_module

    def load(name):
        # The source can change after the package scan but before import.
        lazy_package.write_text('def scale(x): return x * 3\n')
        return original(name)

    monkeypatch.setattr(owner, 'import_module', load)
    previous = list(sys.meta_path)
    with pytest.raises(RuntimeError, match='BoltOps source changed'):
        owner.prepare()
    assert previous == sys.meta_path
    assert 'boltops.helper' not in sys.modules and owner.active_identity_healthy()


@pytest.mark.parametrize('package', [False, True])
def test_sourceless_module_is_not_admitted(lazy_package, tmp_path, package):
    import py_compile
    from hcu_vllm_das.moe.int8_identity import FrozenFiles

    helper = lazy_package
    if package:
        folder = helper.with_suffix('')
        folder.mkdir()
        helper = helper.rename(folder / '__init__.py')
    py_compile.compile(str(helper), cfile=str(helper.with_suffix('.pyc')), doraise=True)
    helper.unlink()
    native = tmp_path / 'native.co'
    native.write_bytes(b'native')
    base = FrozenFiles.capture({'native': native})
    assert owner.include_optional_identity(base) is base
    assert not owner.identity_files()
    with pytest.raises(RuntimeError, match='requires.*BoltOps'):
        owner.prepare()
    assert 'boltops' not in sys.modules
    base.validate()


@pytest.mark.parametrize('cache', ['matching', 'changed', 'replaced', 'late_import'])
def test_lazy_helper_cache_after_prepare(lazy_package, monkeypatch, tmp_path, cache):
    from importlib.util import cache_from_source
    import py_compile
    from hcu_vllm_das import int8_activation as activation
    from hcu_vllm_das.moe.int8_identity import FrozenFiles

    native = tmp_path / 'native.co'
    native.write_bytes(b'native')
    base = owner.include_optional_identity(FrozenFiles.capture({'native': native}))
    monkeypatch.setattr(activation, '_published', SimpleNamespace(
        identity=base, architecture='gfx936', minimax_conflict=None))
    monkeypatch.setattr(activation, '_failure', False)
    monkeypatch.setattr(activation, 'require_published', lambda: 'gfx936')
    helper = lazy_package
    pyc = Path(cache_from_source(str(helper)))
    mode = py_compile.PycInvalidationMode.UNCHECKED_HASH
    if cache == 'replaced':
        py_compile.compile(str(helper), doraise=True, invalidation_mode=mode)
    prepared = owner.prepare()
    factor = activation.compile_factor()
    assert 'boltops.helper' not in sys.modules
    other = tmp_path / 'to_compile.py'
    other.write_text(helper.read_text() if cache == 'matching' else 'def scale(x): return x * 3\n')
    py_compile.compile(str(other), cfile=str(pyc), dfile=str(helper),
                       doraise=True, invalidation_mode=mode)
    args = dict.fromkeys(inspect.signature(_plain_entry).parameters)
    args['hidden_states'] = torch.tensor([1., 2.])
    if cache == 'matching':
        assert activation.compile_factor() == factor
        with monkeypatch.context() as probe:
            probe.setattr(owner._ReadOnlyLoader, 'get_code',
                          lambda *_: pytest.fail('recompiled an unchanged cache'))
            assert activation.compile_factor() == factor
        assert owner.prepare().function is prepared.function
        assert prepared(**args).tolist() == [2., 4.]
        return
    if cache == 'late_import':
        # No health check between the cache change and the first actual import.
        assert prepared(**args).tolist() == [2., 4.]
    assert activation.compile_factor() == factor + ':boltops-invalid'
    pyc.unlink()
    assert activation.compile_factor() == factor + ':boltops-invalid'
    with pytest.raises(RuntimeError, match='identity check failed'):
        prepared(**args)
    with pytest.raises(RuntimeError, match='identity check failed'):
        owner.prepare()
    assert not activation._failure


@pytest.mark.parametrize('change', ['source', 'sourceless', 'guard'])
def test_late_import_guard_rejects_unregistered_code(lazy_package, change):
    import py_compile
    from importlib import import_module

    prepared = owner.prepare()
    assert owner.prepare().function is prepared.function
    assert sys.meta_path.count(owner._LAZY_IMPORTS) == 1
    assert owner._LAZY_IMPORTS.find_spec('unrelated.module') is None
    if change == 'guard':
        sys.meta_path.remove(owner._LAZY_IMPORTS)
    else:
        lazy_package.write_text('raise AssertionError("unexpected import")\n')
        if change == 'sourceless':
            py_compile.compile(str(lazy_package), cfile=str(lazy_package.with_suffix('.pyc')),
                               doraise=True)
            lazy_package.unlink()
        with pytest.raises(RuntimeError, match='BoltOps.*source'):
            import_module('boltops.helper')
        assert 'boltops.helper' not in sys.modules
    assert not owner.active_identity_healthy()
    with pytest.raises(RuntimeError, match='identity check failed'):
        prepared()


def test_ignore_unrelated_bytecode_and_preserve_entry_path_check(dispatcher_module, tmp_path):
    module = dispatcher_module
    module.fused_experts_impl = _plain_entry
    assert owner.identity_files()
    (tmp_path / 'boltops' / 'ignored.pyc').touch()
    prepared = owner.prepare()
    module.__file__ = str(tmp_path / 'external.py')
    with pytest.raises(RuntimeError, match='outside the frozen'):
        owner.prepare()
    assert owner.active_identity_healthy() and prepared.function is _plain_entry
