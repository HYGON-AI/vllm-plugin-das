import hashlib
import sys
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import slimquant_legacy_moec as bridge


def geometry():
    parallel = SimpleNamespace(
        use_ep=True, ep_size=8, tp_size=1, dp_size=1,
        all2all_backend="allgather_reducescatter",
    )
    moe = SimpleNamespace(
        moe_parallel_config=parallel, num_experts=256,
        experts_per_token=8, in_dtype=torch.bfloat16, max_num_tokens=16384,
    )
    return moe, SimpleNamespace(_slimquant_geometry=(32, 7168, 2048))


@pytest.mark.parametrize("owner,name,value", [
    ("layer", "_slimquant_geometry", (64, 7168, 2048)),
    ("layer", "_slimquant_geometry", (32, 7168, 1024)),
    ("layer", "_slimquant_geometry", (32, 4096, 2048)),
    ("moe", "num_experts", 128),
    ("moe", "experts_per_token", 4),
    ("moe", "in_dtype", torch.float16),
    ("moe", "swiglu_limit", 6.5),
    ("moe", "activation", "swiglustep"),
    ("moe", "max_num_tokens", 32768),
    ("moe", "max_num_tokens", 0),
    ("parallel", "use_ep", False),
    ("parallel", "ep_size", 4),
    ("parallel", "tp_size", 2),
    ("parallel", "dp_size", 2),
    ("parallel", "all2all_backend", "deepep_high_throughput"),
])
def test_only_qualified_geometry(owner, name, value):
    moe, layer = geometry()
    assert bridge.qualified_geometry(moe, layer)
    setattr({"moe": moe, "layer": layer, "parallel": moe.moe_parallel_config}[owner], name, value)
    assert not bridge.qualified_geometry(moe, layer)


@pytest.mark.parametrize("architecture,host,accepted", [
    ("gfx936", True, True), ("gfx936:sramecc+", True, True),
    ("gfx938", True, False), ("gfx936", False, False),
])
def test_architecture_and_host_gate(monkeypatch, architecture, host, accepted):
    moe, layer = geometry()
    layer.w13_weight = SimpleNamespace(is_cuda=True, device="cuda:0")
    monkeypatch.setattr(bridge.torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName=architecture))
    monkeypatch.setattr(bridge, "qualified_host", lambda: host)
    sentinel = object()
    monkeypatch.setattr(bridge, "LegacyMoeC", lambda layer: sentinel)
    result = bridge.prepare_legacy_moec(moe, layer)
    assert result is (sentinel if accepted else None)


def test_cpu_never_initializes_host(monkeypatch):
    moe, layer = geometry()
    layer.w13_weight = torch.empty(0)
    monkeypatch.setattr(bridge, "qualified_host", lambda: pytest.fail("CPU imported host"))
    assert bridge.prepare_legacy_moec(moe, layer) is None


@pytest.mark.parametrize("changed", [None, "version", "source", "missing"])
def test_vendor_version_and_source_pin(monkeypatch, tmp_path, changed):
    root = tmp_path / "aiter"
    root.mkdir()
    source = root / "moe.py"
    source.write_bytes(b"qualified host")
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(__file__=str(root / "__init__.py")))
    monkeypatch.setattr(bridge, "_HOST_SOURCES", {"moe.py": hashlib.sha256(source.read_bytes()).hexdigest()})
    monkeypatch.setattr(bridge, "version", lambda name: bridge._VERSIONS[name] if changed != "version" else "different")
    if changed == "source":
        source.write_bytes(b"changed host")
    elif changed == "missing":
        source.unlink()
    bridge.qualified_host.cache_clear()
    try:
        assert bridge.qualified_host() is (changed is None)
    finally:
        bridge.qualified_host.cache_clear()


def fake_host(monkeypatch, *, available=True, correct_family=True):
    family = object()
    calls = []
    selected = SimpleNamespace(
        solution_type=family if correct_family else object(), quant_type="W4A8",
        config={"MODE": 1}, need_shuffle=True, need_shuffle_scale=False,
    )

    def get_config(**kwargs):
        calls.append(("config", kwargs))
        return available, selected

    def shuffle(first, second, config):
        calls.append(("shuffle", first, second, config))
        return first, second

    def apply(*args, **kwargs):
        calls.append(("apply", args, kwargs))
        return args[0]

    module = SimpleNamespace(
        MoeQuantType=SimpleNamespace(W4A8="W4A8"),
        MoeSolutionType=SimpleNamespace(MOE_C=family),
        aiter_moe=apply, aiter_moe_shfl_weight=shuffle,
        get_aiter_moe_config=get_config,
    )
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "aiter.moe", module)
    return calls


def test_raw_checkpoint_scales_and_char_container_are_preserved(monkeypatch):
    calls = fake_host(monkeypatch)
    layer = SimpleNamespace(
        w13_weight=torch.tensor([-128, 127], dtype=torch.int8),
        w2_weight=torch.tensor([16, -16], dtype=torch.int8),
        w13_weight_scale=torch.tensor([0.001]),
        w2_weight_scale=torch.tensor([0.002]),
    )
    provider = bridge.LegacyMoeC(layer)
    inputs = torch.ones((8, 7168), dtype=torch.bfloat16)
    routes = torch.ones((8, 8), dtype=torch.float32)
    ids = torch.zeros((8, 8), dtype=torch.int32)
    assert provider(inputs, routes, ids) is inputs
    assert calls[1][0] == "shuffle"
    assert calls[1][1] is layer.w13_weight
    assert calls[1][2] is layer.w2_weight
    options = calls[-1][2]
    assert options["w1_scale"] is layer.w13_weight_scale
    assert options["w2_scale"] is layer.w2_weight_scale
    assert options["global_num_experts"] == 32
    assert options["use_weight_shuffle"] is True
    assert options["output_dtype"] == torch.bfloat16
    count = sum(call[0] == "config" for call in calls)
    other = bridge.LegacyMoeC(layer)
    assert other.config(8) is provider.config(8)
    assert sum(call[0] == "config" for call in calls) == count
    for tokens in (0, 16385):
        with pytest.raises(ValueError, match="1..16384"):
            provider.config(tokens)
    assert provider(inputs[:0], routes[:0], ids[:0]).shape == (0, 7168)


@pytest.mark.parametrize("available,correct_family", [(False, True), (True, False)])
def test_never_silently_changes_layout(monkeypatch, available, correct_family):
    calls = fake_host(monkeypatch, available=available, correct_family=correct_family)
    layer = SimpleNamespace(w13_weight=object(), w2_weight=object())
    with pytest.raises(RuntimeError, match="unavailable"):
        bridge.LegacyMoeC(layer)
    assert not any(call[0] == "shuffle" for call in calls)
