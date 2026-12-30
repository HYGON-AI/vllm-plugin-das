# SPDX-License-Identifier: Apache-2.0
"""Exercise real layer dispatch and plan resolution with CPU vendor leaves."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.moe import aiter_plans
from hcu_vllm_das.moe import aiter_fp8 as api
from hcu_vllm_das.quantization import qwen3_235b_channel_fp8 as q3
from hcu_vllm_das.quantization import qwen35_channel_fp8 as q35
from hcu_vllm_das.quantization import qwen4_channel_fp8 as q4


@pytest.fixture
def vendor(monkeypatch):
    calls = []

    def query(*args, **kwargs):
        calls.append(args[0])
        return True, NS(
            quant_type=args[8], solution_type=kwargs["spec_sol_type"] or "triton",
            dtype=args[7], config={"BLOCK_SIZE_M": 32},
            need_shuffle=bool(kwargs["use_shuffle"]), need_shuffle_scale=False,
        )

    module = NS(get_aiter_moe_config=query, MoeQuantType=NS(FP8_W8A8="fp8_w8a8"))
    monkeypatch.setattr(api, "_vendor", lambda: module)
    for cache in aiter_plans._CACHES.values():
        cache.cache_clear()
    yield module, calls
    for cache in aiter_plans._CACHES.values():
        cache.cache_clear()


@pytest.mark.parametrize("cls,experts", [
    (q3.Qwen3235BChannelFp8Experts, q3.PROBLEM.experts),
    (q35.Qwen35ChannelFp8Experts, q35._A3B.experts),
    (q4.Qwen4ChannelFp8Experts, q4.EXPERTS),
])
def test_dynamic_batches_across_layers(monkeypatch, vendor, cls, experts):
    _, calls = vendor
    plans = {}

    def run(x, weights, ids, prepared, plan, output):
        assert plans.setdefault(x.shape[0], plan) is plan
        assert prepared is output.prepared

    monkeypatch.setattr(api, "run", run)

    def build_layer():
        bindings = tuple(object() for _ in range(4))
        checks = []

        def validate(actual):
            assert actual == bindings
            checks.append(True)

        layer = NS(
            problem=q35._A3B, moe_config=NS(num_logical_experts=experts),
            prepared=NS(validate_bindings=validate),
            quant_config=NS(w1_scale=bindings[2], w2_scale=bindings[3]),
        )
        if cls is q4.Qwen4ChannelFp8Experts:
            layer.run = cls.run.__get__(layer)
        return layer, bindings, checks

    layers = [build_layer() for _ in range(32)]
    for _ in range(2):
        for tokens in range(2, 258):
            for layer, bindings, checks in layers:
                cls.apply(
                    layer, layer, NS(shape=(tokens,)), *bindings[:2], None, None,
                    q35.MoEActivation.SILU, experts, None, None, None, None, None, None, False,
                )
        assert calls == list(range(2, 258))
        assert len(plans) == len({id(p.vendor_config) for p in plans.values()}) == 256
    assert all(len(checks) == 512 for _, _, checks in layers)


def test_scope_and_immutability(monkeypatch, vendor):
    _, calls = vendor
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    p = q35._A3B
    plan = api.shared_config(p)
    assert api.shared_config(p) is plan
    with pytest.raises(TypeError):
        plan.vendor_config.config["BLOCK_SIZE_M"] = 64
    with pytest.raises(FrozenInstanceError):
        plan.vendor_config.need_shuffle = False
    with pytest.raises(TypeError):
        api.shared_config(p, use_shuffle=1)
    with pytest.raises(ValueError):
        api.shared_config(replace(p, tokens=True))
    assert api.shared_config(q35._A10B) is not plan
    assert api.shared_config(replace(p, n1=p.n1 // 2)) is not plan
    assert api.shared_config(replace(p, architecture="gfx936")) is not plan
    assert api.shared_config(p, use_shuffle=False) is not plan
    assert api.shared_config(p, solution_type=None) is plan
    assert api.shared_config(p, solution_type="asm") is not plan
    profile = api.QualifiedProfile(p.weight_key, True, (("BLOCK_SIZE_M", 64),), "test", 8192)
    assert api.shared_config(p, profiles=[profile]) is not plan
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert api.shared_config(p) is not plan
    monkeypatch.setattr(aiter_plans, "os", NS(getpid=lambda: -1))
    assert api.shared_config(p) is not plan
    assert len(calls) == 9


def test_lru_evicts_oldest(vendor):
    _, calls = vendor
    limit = aiter_plans._CACHES["fp8"].cache_info().maxsize
    for n in range(1, limit + 2):
        api.shared_config(replace(q35._A3B, tokens=n))
    assert aiter_plans._CACHES["fp8"].cache_info().currsize == limit
    api.shared_config(replace(q35._A3B, tokens=1))
    assert calls.count(1) == 2


def test_failed_and_nested_configs_are_not_shared(vendor):
    module, calls = vendor
    query = module.get_aiter_moe_config

    def lookup(*args, **kwargs):
        found, config = query(*args, **kwargs)
        config.config["future"] = []
        return len(calls) > 1, config

    module.get_aiter_moe_config = lookup
    with pytest.raises(NotImplementedError):
        api.shared_config(q35._A3B)
    api.shared_config(q35._A3B).vendor_config.config["future"].append(1)
    assert not api.shared_config(q35._A3B).vendor_config.config["future"]
    assert len(calls) == 3


def test_native_and_resolved_policies_do_not_share_mutable_plans(vendor):
    module, calls = vendor
    query = module.get_aiter_moe_config
    shape = (17, 128, 1536, 2048, 2048, 8, 0, torch.bfloat16)

    def resolve(fn, *problem):
        return fn(*problem, use_shuffle=1, spec_sol_type="moe_c")[1]

    for _ in range(3):
        for kind in ("w4a8", "fp8_w8a8"):
            family = "fp8" if kind == "fp8_w8a8" else "w4a8"
            frozen = aiter_plans.shared_plan(query, resolve, *shape, kind, family=family)
            assert frozen.quant_type == kind
            with pytest.raises(TypeError):
                frozen.config["BLOCK_SIZE_M"] = 64
        ok, native = aiter_plans.shared_plan(
            query, None, *shape, "w8a8", use_shuffle=0, spec_sol_type=None,
        )
        assert ok and native.quant_type == "w8a8" and isinstance(native.config, dict)
    assert calls == [17, 17, 17]


def test_unknown_native_payload_is_never_shared():
    def query():
        return True, NS(config={"workspace": torch.zeros(2)})

    plan = aiter_plans.shared_plan(query, None)
    assert aiter_plans.shared_plan(query, None) is not plan


def test_miss_with_empty_vendor_object_is_cached_without_the_placeholder():
    calls = []

    def query():
        calls.append(1)
        return False, NS(solution_type=None, config=None)

    for _ in range(2):
        assert aiter_plans.shared_plan(query, None) == (False, None)
    assert len(calls) == 1


@pytest.mark.parametrize("count", [256, 257])
@pytest.mark.parametrize("families", [("int8", "fp8"), ("w4a8", "fp8"), ("int8", "w4a8", "fp8")])
def test_mixed_shapes_do_not_evict_other_quantizations(vendor, count, families):
    module, calls = vendor

    def resolve(fn, *args):
        return fn(*args, use_shuffle=0, spec_sol_type=None)[1]

    for _ in range(2):
        for m in range(1, count + 1):
            for family in families:
                args = (m, 128, 1536, 2048, 2048, 8, 0, torch.bfloat16, family)
                if family == "int8":
                    aiter_plans.shared_plan(module.get_aiter_moe_config, None, *args,
                                            use_shuffle=0, spec_sol_type=None)
                else:
                    aiter_plans.shared_plan(module.get_aiter_moe_config, resolve, *args, family=family)
        assert len(calls) == count * len(families)


def test_int8_snapshot_isolates_layers_and_drops_vendor_state():
    import weakref

    tensors = []
    source = {"BLOCK_SIZE_M": 16}

    def query():
        workspace = torch.empty(4)
        tensors.append(weakref.ref(workspace))
        return True, NS(quant_type="int8_w8a8", solution_type="asm", dtype=torch.bfloat16,
                        need_shuffle=False, need_shuffle_scale=False, config=source,
                        workspace=workspace)

    _, first = aiter_plans.shared_plan(query, None)
    assert tensors[0]() is None
    with pytest.raises(FrozenInstanceError):
        first.solution_type = "triton"
    source["BLOCK_SIZE_M"] = 64
    first.config["BLOCK_SIZE_M"] = 128
    _, second = aiter_plans.shared_plan(query, None)
    assert len(tensors) == 1 and second.config == {"BLOCK_SIZE_M": 16}


@pytest.mark.parametrize("key", ["dtype", "quant_type", "solution_type", "need_shuffle",
                                  "need_shuffle_scale", "config"])
def test_int8_tensor_payload_bypasses_cache(key):
    def query():
        values = {"config": {"BLOCK_SIZE_M": 16}}
        values[key] = {"workspace": torch.empty(1)} if key == "config" else torch.empty(1)
        return True, NS(**values)

    assert aiter_plans.shared_plan(query, None)[1] is not aiter_plans.shared_plan(query, None)[1]
