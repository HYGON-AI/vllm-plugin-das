# SPDX-License-Identifier: Apache-2.0
"""Stock Core function bodies on CPU; no RDMA/device/engine initialization."""

from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import hy4_pcp_mooncake as owned
from hcu_vllm_das.models.hy4_standard import pd_policy
from vllm.distributed.kv_transfer.kv_connector.v1 import base
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as native,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.request import Request, RequestStatus


def config(*, standard=True, method="dfly", producer=False):
    hf = NS(model_type="hy_v4")
    if standard:
        hf = NS(
            model_type="hy_v4_vl",
            architectures=["HYV4VLForConditionalGeneration"],
            text_config=NS(model_type="hy_v4"),
        )
    return NS(
        model_config=NS(hf_config=hf, enforce_eager=True),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=16 if producer else 1,
            data_parallel_size=1 if producer else 16,
            data_parallel_rank=0,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            all2all_backend="deepep_high_throughput",
        ),
        speculative_config=NS(method=method),
        num_reprefillable_tokens=0,
        cache_config=NS(block_size=64),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=True),
        kv_transfer_config=NS(
            get_from_extra_config=lambda key, default=None: default,
            engine_id="cpu",
            kv_role="kv_producer" if producer else "kv_consumer",
            kv_connector="MooncakeConnector",
            kv_connector_module_path=pd_policy.DIRECT_MOONCAKE_MODULE,
        ),
    )


def cache_config():
    return NS(
        kv_cache_groups=[],
        transfer_groups=[],
        has_mamba_layers=False,
        transfer_group_ids=[0],
        select_transfer_block_ids=lambda ids: ids,
    )


def scheduler(cfg):
    return owned.HY4PCPMooncakeScheduler(cfg, "cpu", cache_config())


def request(n, *, producer=False):
    params = {
        "do_remote_prefill": not producer,
        "do_remote_decode": producer,
        "remote_engine_id": "p-engine",
        "remote_bootstrap_addr": "http://p:19033",
        "transfer_id": "xfer-same",
    }
    return Request(
        "request-same",
        list(range(n)),
        SamplingParams(
            max_tokens=1 if producer else 12, extra_args={"kv_transfer_params": params}
        ),
        None,
        cache_salt="same-salt",
    )


@pytest.mark.parametrize("n", [1, 2, 64, 65, 85000])
def test_consumer_replays_exact_last_original_token_with_partial_prefix(n):
    obj = scheduler(config())
    req = request(n)
    for local in (0, max(n - 2, 0), n - 1):
        matched, asynchronous = obj.get_num_new_matched_tokens(req, local)
        assert matched == max(n - 1 - local, 0)
        assert asynchronous == (matched > 0)
    assert req.prompt_token_ids == list(range(n)) and req.num_prompt_tokens == n
    assert req.kv_transfer_params["transfer_id"] == "xfer-same"


def test_native_allocation_full_cache_ack_and_producer_lease_unchanged():
    consumer = scheduler(config())
    req = request(65)

    class Blocks:
        def get_unhashed_block_ids_all_groups(self):
            return ([41],)

    consumer.update_state_after_alloc(req, Blocks(), 1)
    assert consumer._reqs_need_recv[req.request_id][1] == [[41]]
    assert req.kv_transfer_params["do_remote_prefill"] is False
    full = request(65)
    consumer.update_state_after_alloc(full, Blocks(), 0)
    assert consumer._reqs_need_recv[full.request_id][1] == []
    producer = scheduler(config(producer=True))
    req = request(65, producer=True)
    producer.on_new_request(req)
    assert req.num_prompt_tokens == 65 and req.prompt_token_ids[-1] == 64
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    assert producer.request_finished(req, ([7, 8],)) == (True, None)
    assert producer._reqs_need_send[req.request_id][1] == [[7]]


@pytest.mark.parametrize("method", [None, "mtp", "dfly"])
def test_plain_hy4_and_mtp_keep_stock_remote_count(method):
    obj = scheduler(config(standard=False, method=method))
    assert obj._get_remote_prefill_token_count(request(65)) == 65
    obj._has_mamba = True
    assert obj._get_remote_prefill_token_count(request(65)) == 64


def test_external_connector_binds_owned_scheduler_without_global_patch(monkeypatch):
    original = native.MooncakeConnector.__init__
    monkeypatch.setattr(base.KVConnectorBase_V1, "__init__", lambda *args: None)
    obj = owned.MooncakeConnector(
        config(), base.KVConnectorRole.SCHEDULER, cache_config()
    )
    assert type(obj.connector_scheduler) is owned.HY4PCPMooncakeScheduler
    assert (
        original.__globals__["MooncakeConnectorScheduler"]
        is native.MooncakeConnectorScheduler
    )


@pytest.mark.parametrize("alias_has_spec", [False, True])
def test_native_mla_alias_storage_and_transfer_region_are_deduplicated(alias_has_spec):
    # Run the actual stock registration body with real shared CPU storage.
    # Only the external transfer-engine registration leaf is replaced.
    # The owned destructor tolerates pre-constructor failures; no transport
    # resources exist in this registration-only probe.
    obj = object.__new__(owned.HY4PCPMooncakeWorker)
    obj.use_mla = True
    obj.is_kv_consumer = True
    obj._physical_blocks_per_logical_kv_block = 1
    obj._prepared_transfer_regions = {}
    obj._layout_by_peer = {}
    obj._acked_layout_peers = set()
    names = ["model.layers.0.self_attn.attn", "model.layers.78.self_attn.attn"]
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=16, dtype=torch.float32
    )
    obj._layer_specs = dict.fromkeys(names if alias_has_spec else names[:1], spec)
    obj.kv_cache_config = NS(
        num_blocks=4, transfer_groups=[NS(host_resident=False, manager_cls=native.FullAttentionManager)], hisparse_shared_host_pool=False, transfer_group_index_by_layer=dict.fromkeys(names, 0)
    )
    registrations = []
    obj.engine = NS(
        batch_register_memory=lambda ptrs, sizes: (
            registrations.append((ptrs, sizes)) or 0
        )
    )
    obj.transfer_backend = object.__new__(native.TransferEngineBackend)
    obj.transfer_backend._engine = obj.engine
    cache = torch.zeros(4, 64, 16)
    native.MooncakeConnectorWorker.register_kv_caches(
        obj, {names[0]: cache, names[1]: cache.view_as(cache)}
    )
    assert len(registrations) == 1 and len(registrations[0][0]) == 1
    assert obj.kv_caches_base_addr == [cache.data_ptr()]
    assert obj.registered_layer_names == [names[0]]
    assert obj.region_shared_groups == [(0,)]


def native_eight(producer):
    cfg = config(producer=producer)
    cfg.model_config.quantization = "hcu_hy4_ct_w4a8"
    if producer:
        cfg.speculative_config = None
        cfg.parallel_config.prefill_context_parallel_size = 8
    else:
        cfg.parallel_config.data_parallel_size = 8
        cfg.parallel_config.all2all_backend = "deepep_low_latency"
        cfg.model_config.enforce_eager = False
    return cfg


def test_native_ct_pcp8_dp8_dfly_replays_token_at_block_boundary():
    consumer = scheduler(native_eight(False))
    assert consumer.get_num_new_matched_tokens(request(65), 0) == (64, True)
    producer = scheduler(native_eight(True))
    req = request(65, producer=True)
    producer.on_new_request(req)
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    assert producer.request_finished(req, ([7, 8],)) == (True, None)
    assert producer._reqs_need_send[req.request_id][1] == [[7]]


@pytest.mark.parametrize("producer", [True, False])
def test_native_eight_keeps_legacy_and_role_guards(producer):
    cfg = native_eight(producer)
    cfg.model_config.quantization = None
    with pytest.raises(ValueError):
        scheduler(cfg)
    cfg = native_eight(producer)
    cfg.speculative_config = NS(method="mtp")
    with pytest.raises(ValueError):
        scheduler(cfg)
    cfg = native_eight(producer)
    cfg.parallel_config.data_parallel_rank = 8
    with pytest.raises(ValueError):
        scheduler(cfg)
    cfg = native_eight(producer)
    cfg.parallel_config.enable_expert_parallel = False
    with pytest.raises(ValueError):
        scheduler(cfg)


def test_dfly_ct_validates_shadow_configs_and_retains_runtime_providers(monkeypatch):
    from hcu_vllm_das import hy4_dfly_ct as ct

    monkeypatch.setattr(ct.hcu_env, "arch_name", lambda: "gfx938")
    spec = NS(
        target_model_config=NS(quantization=ct.NAME, model_weights="check.pt"),
        draft_model_config=NS(quantization="hcu_channel_w4a8"),
        quantization=None,
    )
    cls = NS(target_model_type="hy_v4")

    def validate(kind, shadow):
        assert kind is cls and shadow is not spec
        assert shadow.target_model_config.quantization == "compressed-tensors"
        assert shadow.draft_model_config.quantization == "compressed-tensors"
        shadow.draft_model_config.model_weights = shadow.target_model_config.model_weights

    ct._adapt(validate, cls, spec)
    assert spec.target_model_config.quantization == ct.NAME
    assert spec.draft_model_config.quantization == "hcu_channel_w4a8"
    assert spec.draft_model_config.model_weights == "check.pt"
    spec.draft_model_config.quantization = "fp8"
    with pytest.raises(ValueError, match="CT checkpoint"):
        ct._adapt(validate, cls, spec)
    monkeypatch.setattr(ct.hcu_env, "arch_name", lambda: "gfx936")
    assert ct._adapt(lambda _, s: s, cls, spec) is spec


def _flash_spec(method, arch):
    target = NS(quantization=method, hf_text_config=NS(model_type="hy_v4_flash"))
    if arch == "gfx936":
        bits = (4, 8) if method == "hcu_channel_w4a8" else (8,)
        groups = {
            f"group_int{n}": {
                "weights": dict(type="int", strategy="channel", num_bits=n),
                "input_activations": dict(type="int", strategy="token", num_bits=8, dynamic=True),
            } for n in bits
        }
        target.model_arch_config = NS(quantization_config={
            "quant_method": "compressed-tensors", "config_groups": groups,
        })
    config = NS(model_type="hy_v4_dfly", mtp_fusion="fuse012", enable_logit_correction=True)
    draft = NS(quantization=method, hf_config=config)
    return NS(target_model_config=target, draft_model_config=draft, quantization=method)


@pytest.mark.parametrize("arch", ["gfx938", "gfx936"])
@pytest.mark.parametrize("method", ["hcu_channel_w4a8", "compressed-tensors"])
def test_flash_dfly_requires_the_upstream_draft_and_retains_providers(monkeypatch, method, arch):
    from hcu_vllm_das import hy4_dfly_ct as ct

    monkeypatch.setattr(ct.hcu_env, "arch_name", lambda: arch)
    monkeypatch.setattr(ct.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    spec = _flash_spec(method, arch)
    target, draft = spec.target_model_config, spec.draft_model_config
    config = draft.hf_config
    cls = NS(target_model_type="hy_v4_flash")

    def validate(kind, shadow):
        assert kind is cls
        assert (shadow is spec) == (method == "compressed-tensors")
        assert shadow.target_model_config.quantization == "compressed-tensors"
        assert shadow.draft_model_config.quantization == "compressed-tensors"
        assert shadow.quantization == "compressed-tensors"
        shadow.draft_model_config.model_weights = "verified"

    assert ct._flash_ct(spec)
    ct._adapt(validate, cls, spec)
    assert draft.model_weights == "verified"
    assert spec.quantization == target.quantization == draft.quantization == method
    if method == "hcu_channel_w4a8":
        with monkeypatch.context() as m:
            m.setattr(draft, "quantization", "fp8")
            with pytest.raises(ValueError, match="CT checkpoint"):
                ct._adapt(validate, cls, spec)
    for obj, field, value in (
        (target.hf_text_config, "model_type", "hy_v4"),
        (target, "quantization", "fp8"),
        (config, "model_type", "other"),
        (config, "mtp_fusion", "slot0"),
        (config, "enable_logit_correction", False),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, field, value)
            assert not ct._flash_ct(spec)
            assert ct._adapt(lambda _, s: s, cls, spec) is spec
    monkeypatch.setattr(ct.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    assert not ct._flash_ct(spec)
    assert ct._adapt(lambda _, s: s, cls, spec) is spec


@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
@pytest.mark.parametrize("method", ["hcu_channel_w4a8", "compressed-tensors"])
def test_flash_dfly_slot0_preserves_core_hidden_correction(monkeypatch, method, arch):
    from hcu_vllm_das import hy4_dfly_ct as ct

    monkeypatch.setattr(ct.hcu_env, "arch_name", lambda: arch)
    monkeypatch.setattr(ct.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    spec = _flash_spec(method, arch)
    config = NS(model_type="hy_v4_dfly", mtp_fusion="slot0", enable_hidden_correction=True)
    spec.draft_model_config.hf_config = config
    cls = NS(target_model_type="hy_v4_flash")

    def validate(kind, shadow):
        assert kind is cls
        assert shadow.target_model_config.quantization == "compressed-tensors"
        assert shadow.draft_model_config.quantization == "compressed-tensors"
        assert shadow.draft_model_config.hf_config is config
        shadow.draft_model_config.model_weights = "verified"

    assert ct._flash_ct(spec)
    ct._adapt(validate, cls, spec)
    assert spec.draft_model_config.model_weights == "verified"
    assert spec.target_model_config.quantization == spec.draft_model_config.quantization == method
    for field, value in (("enable_logit_correction", True),
                         ("enable_hidden_correction", False), ("mtp_fusion", "other")):
        with monkeypatch.context() as m:
            m.setattr(config, field, value, raising=False)
            assert not ct._flash_ct(spec)
    source = spec.target_model_config.hf_config = NS(dfly_enable_logit_correction=True)
    assert not ct._flash_ct(spec)
    source.dfly_enable_logit_correction = False
    source.dfly_use_mtp_fuse012 = True
    assert not ct._flash_ct(spec)
    source.dfly_mtp_fusion = "slot0"
    assert ct._flash_ct(spec)
    monkeypatch.setattr(ct.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    assert not ct._flash_ct(spec)


@pytest.mark.parametrize("method", ["hcu_channel_w4a8", "compressed-tensors"])
def test_gfx936_flash_dfly_requires_integer_ct_on_every_group(monkeypatch, method):
    from hcu_vllm_das import hy4_dfly_ct as ct

    monkeypatch.setattr(ct.hcu_env, "arch_name", lambda: "gfx936")
    monkeypatch.setattr(ct.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    spec = _flash_spec(method, "gfx936")
    cls = NS(target_model_type="hy_v4_flash")
    target = spec.target_model_config
    quant = target.model_arch_config.quantization_config
    group = quant["config_groups"]["group_int8"]

    def unchanged():
        assert not ct._flash_ct(spec)
        assert ct._adapt(lambda _, s: s, cls, spec) is spec

    for obj, key, value in (
        (quant, "quant_method", "fp8"),
        (quant, "config_groups", {}),
        (group["weights"], "type", "float"),
        (group["weights"], "strategy", "tensor"),
        (group["weights"], "num_bits", 16),
        (group["input_activations"], "type", "float"),
        (group["input_activations"], "strategy", "tensor"),
        (group["input_activations"], "num_bits", 4),
        (group["input_activations"], "dynamic", False),
    ):
        with monkeypatch.context() as m:
            m.setitem(obj, key, value)
            unchanged()
    with monkeypatch.context() as m:
        m.delattr(target, "model_arch_config")
        unchanged()
    if method == "hcu_channel_w4a8":
        with monkeypatch.context() as m:
            m.delitem(quant["config_groups"], "group_int8")
            unchanged()
    monkeypatch.setattr(ct.hcu_env, "arch_name", lambda: "gfx928")
    unchanged()


def test_dfly_reuses_scale_and_dtype_requirements_for_fused_weights():
    from hcu_vllm_das import hy4_dfly_ct as ct

    dtypes = {"a.norm.weight": torch.bfloat16}
    for layer in ("gate_proj", "up_proj", "down_proj"):
        dtypes[f"a.{layer}.weight"] = torch.bfloat16
        dtypes[f"a.{layer}.weight_scale"] = torch.float32
    result = ct._int8_dtypes(dtypes.copy(), {
        "a.norm.weight": NS(dtype=torch.int8),
        "a.down_proj.weight": NS(dtype=torch.bfloat16),
        "a.gate_up_proj.weight": NS(dtype=torch.int8),
    })
    assert result == dict(dtypes, **{
        "a.gate_proj.weight": torch.int8, "a.up_proj.weight": torch.int8,
    })


def test_disabled_custom_ops_registers_no_dfly_hooks(monkeypatch):
    from hcu_vllm_das import hy4_dfly_ct as ct

    monkeypatch.setattr(ct.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    monkeypatch.setattr(ct.post_import, "on_module_loaded", lambda *_: pytest.fail())
    ct.install()
