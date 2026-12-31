# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_aux as aux


def spec(method, source):
    return NS(
        method=method,
        target_model_config=NS(hf_config=NS(model_type="qwen4_exp"), hf_overrides={}),
        draft_model_config=NS(hf_config=NS(aux_hidden_state=source)),
    )


@pytest.mark.parametrize("method", ["dflash", "dspark", "extract_hidden_states"])
@pytest.mark.parametrize("source", ["hc_mean", "hc_mix", None, "", "bogus"])
def test_tap(method, source):
    cfg = spec(method, source)
    if source in ("hc_mean", "hc_mix"):
        assert aux._source(cfg) == source
    else:
        with pytest.raises(ValueError, match="aux_hidden_state"):
            aux._source(cfg)


@pytest.fixture
def patched(monkeypatch):
    import vllm.platforms
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig as Config,
    )

    monkeypatch.delenv("VLLM_HCU_GDN_REPLAY_DP2", raising=False)
    platform = NS(is_rocm=lambda: True, device_name="hcu")
    monkeypatch.setattr(vllm.platforms, "current_platform", platform)
    calls = []

    def verify(config):
        calls.append(config.speculative_config)
        if getattr(config, "reject", False):
            raise ValueError("Core PLE check")

    monkeypatch.setattr(Config, "verify_and_update_config", staticmethod(verify))
    monkeypatch.setattr(SpeculativeConfig, "compute_hash", lambda _: "original")
    aux._install_config()
    aux._install_config()
    return (
        Config.verify_and_update_config,
        SpeculativeConfig.compute_hash,
        calls,
        platform,
    )


def test_scoped_overrides_and_cache_key(patched):
    verify, compute, calls, platform = patched
    cfg = spec("dspark", None)
    cfg.target_model_config.hf_overrides = {
        "text_config": {"aux_hidden_state": "hc_mix", "num_hidden_layers": 40},
        "max_position_embeddings": 256,
    }
    engine = NS(speculative_config=cfg, parallel_config=NS(pipeline_parallel_size=1))
    verify(engine)
    assert calls == [None] and engine.speculative_config is cfg
    assert vars(cfg.draft_model_config.hf_config) == {"aux_hidden_state": "hc_mix"}
    before = compute(cfg)
    cfg.target_model_config.hf_overrides["aux_hidden_state"] = "hc_mean"
    verify(engine)
    assert compute(cfg) != before
    before = compute(cfg)
    cfg.draft_model_config.hf_config.dspark_target_layer_ids = [1, 2]
    assert compute(cfg) != before
    cfg.target_model_config.hf_config.model_type = "other"
    assert compute(cfg) == "original"
    engine.reject = True
    with pytest.raises(ValueError, match="Core PLE"):
        verify(engine)
    assert engine.speculative_config is cfg
    engine.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="PP=1"):
        verify(engine)
    engine.reject = False
    platform.device_name = "cpu"
    verify(engine)
    assert calls[-1] is cfg


@pytest.mark.parametrize("method", ["mtp", "ngram", "ngram_gpu", "eagle"])
def test_other_methods_use_core(patched, method):
    verify, compute, calls, _ = patched
    cfg = spec(method, None)
    verify(NS(speculative_config=cfg))
    assert calls == [cfg]
    assert compute(cfg) == "original"


@pytest.fixture
def installed(monkeypatch):
    from vllm.models.qwen4_exp.amd import model as core

    class Model(torch.nn.Module):
        def __init__(self, *, vllm_config):
            super().__init__()
            self.layers = range(40)

    class Wrapper:
        has_own_lm_head = has_own_embed_tokens = False

    # Install the production patches without modifying Core classes globally.
    class Decoder(core.Qwen4ExpDecoderLayer):
        pass

    monkeypatch.setattr(core, "Qwen4ExpModel", Model)
    monkeypatch.setattr(core, "Qwen4ExpDecoderLayer", Decoder)
    monkeypatch.setattr(core, "Qwen4ExpForCausalLM", Wrapper)
    monkeypatch.setattr(
        core, "Qwen4ExpForConditionalGeneration", type("MM", (Wrapper,), {})
    )
    aux._install_model()
    aux._install_model()
    return core


def test_hc_mix_preserves_decoder_prefetch(installed, monkeypatch):
    from vllm.model_executor.offloader.prefetch import PrefetchOffloader

    events = []
    for name in ("wait_prefetch", "start_prefetch"):
        monkeypatch.setattr(
            torch.ops.vllm,
            name,
            lambda tensor, idx, name=name: events.append((name, idx)),
            raising=False,
        )

    class TracedLayer(Layer):
        def linear_attn(self, hidden_states):
            events.append(("compute", self.idx))
            return super().linear_attn(hidden_states)

    layers = [TracedLayer(), TracedLayer()]
    offloader = NS(prefetch_step=1, module_offloaders=layers)
    for idx, layer in enumerate(layers):
        layer.idx = idx
        PrefetchOffloader._hook_module_forward(offloader, idx, layer)
    model = NS(
        layers=layers,
        _hcu_aux_source="hc_mix",
        _aux_hidden_state_layers=(0,),
        use_hc_sequence_parallel=False,
        config=NS(hc_count=2, hidden_size=1),
        hyper_connection_mixer=Mixer(),
    )
    ids = torch.arange(2)
    for _ in range(2):
        _, taps = aux._forward(
            model,
            ids,
            ids,
            inputs_embeds=ids.float()[:, None],
            query_start_loc=ids,
            ngram_context=ids,
        )
        torch.testing.assert_close(taps[0], layers[0].seen)
    assert (
        events
        == [
            ("wait_prefetch", 0),
            ("compute", 0),
            ("start_prefetch", 1),
            ("wait_prefetch", 1),
            ("compute", 1),
            ("start_prefetch", 0),
        ]
        * 2
    )


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize(
    "method, native, explicit, expected",
    [
        ("dflash", True, None, (40, 10, 20, 30, 39)),
        ("dflash", True, [3, 5], (4, 6)),
        ("dflash", False, None, (2, 20, 37)),
        ("dspark", False, None, (2, 20, 37)),
    ],
)
def test_default_aux_layers(installed, multimodal, method, native, explicit, expected):
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        set_eagle3_aux_hidden_state_layers,
    )

    cfg = spec(method, "hc_mix")
    if native:
        cfg.draft_model_config.hf_config.dflash_config = {
            "use_hc": True,
            "mtp_prefix": True,
            "target_layer_ids": explicit,
        }
    model = installed.Qwen4ExpForCausalLM()
    model.model = installed.Qwen4ExpModel(vllm_config=NS(speculative_config=cfg))
    if multimodal:
        wrapper = installed.Qwen4ExpForConditionalGeneration()
        wrapper.language_model = model
        model = wrapper
    set_eagle3_aux_hidden_state_layers(model, cfg)
    assert model.get_eagle3_aux_hidden_state_layers() == expected


@pytest.mark.parametrize(
    "selection, expected",
    [
        ("default", [443, 116, 226, 336, 435]),
        ("target_ids", [17, 127, 237, 347, 443]),
        ("boundaries", [6, 116, 226, 336, 435]),
    ],
)
def test_native_dmtp_fc_input_order(installed, selection, expected):
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        set_eagle3_aux_hidden_state_layers,
    )

    cfg = spec("dflash", None)
    dc = {
        "use_hc": True,
        "mtp_prefix": True,
        "target_hidden_source": "post_next_hc_mix",
    }
    layer_ids = [0, 10, 20, 30, 39]
    if selection == "target_ids":
        dc["target_layer_ids"] = layer_ids
    elif selection == "boundaries":
        cfg.draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids = layer_ids
    cfg.draft_model_config.hf_config.dflash_config = dc
    model = installed.Qwen4ExpForCausalLM()
    inner = installed.Qwen4ExpModel(vllm_config=NS(speculative_config=cfg))
    model.model = inner
    inner.layers = torch.nn.ModuleList(Layer() for _ in range(40))
    inner.use_hc_sequence_parallel = False
    inner.config = NS(hc_count=2, hidden_size=1)
    inner.hyper_connection_mixer = Mixer()
    set_eagle3_aux_hidden_state_layers(model, cfg)

    ids = torch.arange(1)
    out, taps = inner(
        ids, ids, inputs_embeds=torch.ones(1, 1), query_start_loc=ids, ngram_context=ids
    )
    # The old decoder had no sink at boundary zero and emitted the final
    # output in its place. Check feature values and order, not just FC width.
    assert inner.layers[0].seen.item() == 6
    assert out.item() == 443
    assert torch.cat(taps, dim=-1).tolist() == [expected]


def test_native_dmtp_default_layers_change_cache_key(patched):
    _, compute, _, _ = patched
    cfg = spec("dflash", "hc_mix")
    before = compute(cfg)
    cfg.draft_model_config.hf_config.dflash_config = {
        "use_hc": True,
        "mtp_prefix": True,
    }
    assert compute(cfg) != before


class Mixer:
    def combine(self, x, y, inj):
        return x + torch.cat((y, 2 * y), dim=-1)

    def mix(self, x):
        a, b = x.chunk(2, dim=-1)
        return x, 2 * a + b, 1

    def combine_and_mix(self, x, y, inj):
        return self.mix(self.combine(x, y, inj))


class Layer(torch.nn.Module):
    use_hc_sequence_parallel = use_sequence_parallel = False
    layer_type = "linear_attention"
    attn_hyper_connection = mlp_hyper_connection = Mixer()

    def ple(self, x, *args):
        return x + 1

    def linear_attn(self, hidden_states):
        self.seen = hidden_states
        return torch.ones_like(hidden_states)

    def mlp(self, x):
        return torch.ones_like(x)

    def forward(self, **kwargs):
        from vllm.models.qwen4_exp.amd.model import Qwen4ExpDecoderLayer

        return Qwen4ExpDecoderLayer.forward(self, **kwargs)


@pytest.mark.parametrize("source", ["hc_mean", "hc_mix"])
def test_capture_matches_decoder_and_final_boundary(installed, source):
    layers = [Layer(), Layer()]
    layers[1].ple = None
    model = NS(
        layers=layers,
        _hcu_aux_source=source,
        _aux_hidden_state_layers=(0, 1, 2),
        use_hc_sequence_parallel=False,
        config=NS(hc_count=2, hidden_size=1),
        hyper_connection_mixer=Mixer(),
    )
    x = torch.tensor([[1.0], [2.0]])
    ids = torch.arange(2)
    out, taps = aux._forward(
        model,
        ids,
        ids,
        inputs_embeds=x,
        query_start_loc=ids,
        ngram_context=ids,
        deepstack_input_embeds={"deepstack_input_embeds_0": x},
    )
    # Input (x,x); PLE +1; two residuals +(2,4) per layer; deepstack +x.
    torch.testing.assert_close(out, 6 * x + 19)
    if source == "hc_mean":
        expected = [x, 2 * x + 4, 2 * x + 7]
    else:
        expected = [3 * x + 3, 6 * x + 11, out]
        torch.testing.assert_close(taps[:2], [layer.seen for layer in layers])
    torch.testing.assert_close(taps, expected)
    with pytest.raises(ValueError, match="boundaries"):
        aux._set_layers(NS(model=model), (3,))


def test_legacy_dmtp_requires_explicit_source():
    cfg = spec("dflash", None)
    dc = {"use_hc": True, "mtp_prefix": True}
    cfg.draft_model_config.hf_config.dflash_config = dc
    with pytest.raises(ValueError):
        aux._source(cfg)
    dc["target_hidden_source"] = "post_next_hc_mix"
    assert aux._source(cfg) == "hc_mix"


def test_plain_dflash2_initializes_both_core_objects(monkeypatch):
    from hcu_vllm_das import qwen4_dmtp
    from vllm.model_executor.models import qwen3_dflash2 as model
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator

    class Plain:
        def __init__(self, vllm_config, *args, **kwargs):
            self.vllm_config = vllm_config

    monkeypatch.setattr(model, "DFlash2Qwen3ForCausalLM", Plain)
    monkeypatch.setattr(model, "EntryClass", Plain, raising=False)
    monkeypatch.setattr(model, "_hcu_qwen4_dmtp_patched", False, raising=False)
    monkeypatch.setattr(speculator, "DFlash2Speculator", Plain)
    qwen4_dmtp._patch_dflash2_model_and_speculator()
    config = NS(speculative_config=spec("dflash", "hc_mix"))
    assert model.EntryClass(vllm_config=config).vllm_config is config
    assert speculator.DFlash2Speculator(config, "cpu").vllm_config is config


def test_sequence_parallel_gathers_selected_taps_once(monkeypatch):
    from vllm.models.qwen4_exp.amd import model as core

    calls = []
    monkeypatch.setattr(core, "sp_shard", lambda x: x[:2])

    def gather(x):
        calls.append(tuple(x.shape))
        return torch.cat([x, x + 10], dim=0)

    monkeypatch.setattr(core, "sp_all_gather", gather)
    model = NS(
        layers=[Layer()],
        _hcu_aux_source="hc_mean",
        _aux_hidden_state_layers=(1, 0),
        use_hc_sequence_parallel=True,
        config=NS(hc_count=2, hidden_size=1),
        hyper_connection_mixer=Mixer(),
    )
    ids = torch.arange(3)
    out, taps = aux._forward(
        model,
        ids,
        ids,
        inputs_embeds=ids.float()[:, None],
        query_start_loc=ids,
        ngram_context=ids,
    )
    assert calls == [(2, 3)]
    assert out.is_contiguous()
    assert out.flatten().tolist() == [11, 14, 21]
    assert taps[0].flatten().tolist() == [4, 5, 14]
    assert taps[1].flatten().tolist() == [0, 1, 10]


@pytest.mark.parametrize("sp", [False, True])
def test_dmtp_publishes_pre_mixer_streams_on_every_forward(installed, monkeypatch, sp):
    from vllm.models.qwen4_exp.amd import model as core

    if sp:
        monkeypatch.setattr(core, "sp_shard", lambda x: x[:2])
        monkeypatch.setattr(
            core, "sp_all_gather", lambda x: torch.cat([x, x + 10], dim=0)
        )
    buffer = torch.full((4, 2), -1.0)
    model = NS(
        layers=[Layer()],
        _hcu_aux_source="hc_mix",
        _aux_hidden_state_layers=(0, 1),
        _mtp_hidden_buffer=buffer,
        use_hc_sequence_parallel=sp,
        config=NS(hc_count=2, hidden_size=1),
        hyper_connection_mixer=Mixer(),
    )
    ids = torch.arange(3)
    for offset in (0, 7):
        x = ids.float()[:, None] + offset
        sample, taps = aux._forward(
            model, ids, ids, inputs_embeds=x, query_start_loc=ids, ngram_context=ids
        )
        streams = torch.cat((x + 3, x + 5), dim=1)
        if sp:
            streams[2] = streams[0] + 10
        torch.testing.assert_close(buffer[:3], streams)
        torch.testing.assert_close(buffer[3], torch.full((2,), -1.0))
        torch.testing.assert_close(taps[-1], sample)
        assert model._mtp_hidden_buffer is buffer


def test_dflash_target_layer_offset():
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
    )

    cfg = spec("dflash", "hc_mix")
    cfg.draft_model_config.hf_config.dflash_config = {
        "target_layer_ids": [19, 23, 27, 31, 35]
    }
    assert get_eagle3_aux_layers_from_config(cfg) == (20, 24, 28, 32, 36)


def _replay_config():
    return NS(
        model_config=NS(dtype=torch.bfloat16),
        speculative_config=NS(method="dflash", num_speculative_tokens=3),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        cache_config=NS(
            enable_prefix_caching=True,
            replayssm_buffer_len=16,
            use_replayssm=True,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
        ),
        use_v2_model_runner=True,
        kv_transfer_config=None,
        scheduler_config=NS(max_num_seqs=64),
        additional_config={"existing": True},
    )


@pytest.mark.parametrize("opaque", [True, False])
def test_replay_owns_state_and_separates_compile_key(patched, opaque):
    verify, compute, _, _ = patched
    cfg = _replay_config()
    cfg.speculative_config = spec("dflash", "hc_mix")
    cfg.speculative_config.num_speculative_tokens = 3
    if opaque:
        cfg.additional_config = NS(compute_hash=lambda: "opaque")
    original = cfg.additional_config
    before = compute(cfg.speculative_config)
    verify(cfg)
    assert not cfg.cache_config.use_replayssm
    assert cfg.additional_config is original
    assert compute(cfg.speculative_config) != before
    assert not opaque or original.compute_hash() == "opaque"


@pytest.mark.parametrize(
    "conv,ssm",
    [
        ("auto", "auto"),
        ("bfloat16", "auto"),
        ("float32", "auto"),
        ("float32", "float32"),
        ("float16", "float32"),
    ],
)
def test_replay_rejects_effective_dtype_before_mutation(conv, ssm):
    from hcu_vllm_das.qwen4_gdn_replay import configure

    cfg = _replay_config()
    cfg.cache_config.mamba_cache_dtype = conv
    cfg.cache_config.mamba_ssm_cache_dtype = ssm
    before = [vars(x).copy() for x in (cfg.cache_config, cfg.speculative_config)]
    with pytest.raises(ValueError, match="BF16.*FP32"):
        configure(cfg)
    assert before == [vars(x) for x in (cfg.cache_config, cfg.speculative_config)]
    assert cfg.additional_config == {"existing": True}


@pytest.mark.parametrize(
    "part,key,value",
    [
        ("parallel_config", "tensor_parallel_size", 2),
        ("parallel_config", "data_parallel_size", 2),
        ("parallel_config", "enable_dbo", True),
        ("cache_config", "enable_prefix_caching", False),
        ("cache_config", "replayssm_buffer_len", 8),
        ("cache_config", "kv_offloading_size", 8),
        ("cache_config", "mamba_ssm_cache_dtype", "bfloat16"),
        ("speculative_config", "num_speculative_tokens", 5),
        ("speculative_config", "method", "mtp"),
        ("scheduler_config", "max_num_seqs", 128),
        (None, "use_v2_model_runner", False),
        (None, "kv_transfer_config", object()),
    ],
)
def test_replay_rejects_unsupported_configs_without_mutation(part, key, value):
    from hcu_vllm_das.qwen4_gdn_replay import configure

    cfg = _replay_config()
    setattr(getattr(cfg, part) if part else cfg, key, value)
    with pytest.raises(ValueError, match="Qwen4"):
        configure(cfg)
    assert cfg.additional_config == {"existing": True}
    assert cfg.cache_config.use_replayssm


@pytest.mark.parametrize("benchmark", [False, True])
def test_replay_dp2_explicit_opt_in(patched, monkeypatch, benchmark):
    verify, compute, _, _ = patched
    cfg = _replay_config()
    cfg.speculative_config = spec("dflash", "hc_mix")
    cfg.speculative_config.num_speculative_tokens = 3
    cfg.parallel_config.data_parallel_size = 2
    cfg.cache_config.use_replayssm = False
    if benchmark:
        cfg.kv_transfer_config = NS(kv_connector="DecodeBenchConnector", kv_role="kv_both")
    verify(cfg)
    draft = cfg.speculative_config
    assert not hasattr(draft, "_hcu_qwen4_replay")
    direct = compute(draft)
    monkeypatch.setenv("VLLM_HCU_GDN_REPLAY_DP2", "1")
    verify(cfg)
    assert draft._hcu_qwen4_replay and draft._hcu_qwen4_replay_dp2
    assert not cfg.cache_config.use_replayssm
    rank_local = compute(draft)
    draft._hcu_qwen4_replay_dp2 = False
    assert len({direct, rank_local, compute(draft)}) == 3


@pytest.mark.parametrize(
    "part,key,value",
    [
        ("parallel_config", "data_parallel_size", 1),
        ("parallel_config", "data_parallel_size", 3),
        ("parallel_config", "enable_dbo", True),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("speculative_config", "num_speculative_tokens", 7),
        ("speculative_config", "enable_adaptive_verification", True),
        ("kv_transfer_config", "kv_role", "kv_producer"),
        ("kv_transfer_config", "kv_connector_module_path", "third.party"),
        ("kv_transfer_config", "kv_connector", "MooncakeConnector"),
    ],
)
def test_replay_dp2_rejects_unsupported_config(part, key, value):
    from hcu_vllm_das.qwen4_gdn_replay import configure

    cfg = _replay_config()
    cfg.parallel_config.data_parallel_size = 2
    cfg.kv_transfer_config = NS(kv_connector="DecodeBenchConnector", kv_role="kv_both")
    setattr(getattr(cfg, part), key, value)
    with pytest.raises(ValueError, match="Qwen4|VLLM_HCU_GDN_REPLAY_DP2"):
        configure(cfg, dp2=True)
    assert not hasattr(cfg.speculative_config, "_hcu_qwen4_replay")
    assert cfg.cache_config.use_replayssm


def test_replay_dp2_local_rows_and_empty_peer():
    import numpy as np
    from hcu_vllm_das.qwen4_gdn_replay import _RankLocalReplay

    ranks = [_RankLocalReplay.__new__(_RankLocalReplay) for _ in range(2)]
    for rank in ranks:
        rank.rows = torch.ones(30, 64, 5, dtype=torch.int64)
        rank.calls = []
        rank._commit = lambda *args, r=rank: r.calls.append(args)
    computed = torch.arange(64, dtype=torch.int32) + 2176
    for local_sizes in ((14, 14), (15, 13), (8, 0), (0, 8), (7, 8)):
        for rank, n in zip(ranks, local_sizes):
            # A dummy FULL graph can leave pointers but has no pre/post hooks.
            rank.rows.fill_(1)
            ids = torch.arange(n) * 3 + 1
            mask = np.arange(n) == 1
            rank.begin(NS(num_reqs=n, idx_mapping_np=ids.numpy(), prefill_runs_as_decode_np=mask))
            assert not rank.rows.any()
            counts = torch.zeros(n, dtype=torch.int32)
            before = len(rank.calls)
            rank.finish(ids, counts, computed, 2176)
            rank.finish(ids, counts, computed, 2176)
            assert not rank.active and len(rank.calls) == before + bool(n)
            if n:
                mapping, corrected, pool, size = rank.calls[-1]
                assert mapping is ids and pool is computed and size == 2176
                assert torch.equal(corrected, torch.from_numpy(mask).int())
                assert not counts.any()
    # A sparse remap needs the full request pool, not just the active prefix.
    rank.begin(NS(num_reqs=1, idx_mapping_np=np.array([63]), prefill_runs_as_decode_np=None))
    with pytest.raises(RuntimeError, match="acceptance metadata"):
        rank.finish(torch.tensor([63]), torch.tensor([3]), computed[:1], 2176)
    assert not rank.active


def test_replay_layout_and_padded_graph():
    from hcu_vllm_das.qwen4_gdn_replay import _Replay, validate_buffers

    replay = _Replay.__new__(_Replay)
    replay.rows = torch.ones(1, 8, 5, dtype=torch.int64)
    replay.begin(_batch(4, [3] * 4))
    assert not replay.active
    replay.begin(_batch(8, [3] * 7))
    assert replay.active and not replay.rows.any()
    rows = replay.rows[0]
    hist = torch.empty(8, 4, 32, 260)
    state = torch.empty(1, 32, 128, 128)
    validate_buffers(rows, hist, state, 8)
    for args in [
        (rows, hist, state, 9),
        (rows, hist[..., :259], state, 8),
        (rows, hist, state.transpose(2, 3), 8),
        (rows.int(), hist, state, 8),
    ]:
        with pytest.raises(ValueError):
            validate_buffers(*args)


def _batch(padded, drafts, *, eligible=True, prefill=False):
    import numpy as np

    return NS(
        num_reqs_after_padding=padded,
        num_reqs=len(drafts),
        num_draft_tokens=sum(drafts),
        num_draft_tokens_per_req=np.asarray(drafts) if sum(drafts) else None,
        has_prefill=prefill,
        decode_graph_eligible=eligible,
    )


def test_replay_no_empty_commit_and_no_stale_rows(monkeypatch):
    from hcu_vllm_das.qwen4_gdn_replay import _Replay

    replay = _Replay.__new__(_Replay)
    replay.rows = torch.ones(30, 64, 5, dtype=torch.int64)
    replay.history = torch.empty(1)
    calls = []
    replay.commit = lambda *args: calls.append(args[5:9]) or 0
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: NS(cuda_stream=0))
    for batch, active in [
        (_batch(8, [3] * 7), True),
        (_batch(64, [0] * 64, eligible=False, prefill=True), False),
        (_batch(64, [0] + [3] * 63, eligible=False, prefill=True), False),
        (_batch(16, [2] * 16), False),
        (_batch(16, [0] * 16), False),
        (_batch(8, [3, 1, 0, 0, 0, 0, 0], prefill=True), True),
    ]:
        replay.begin(batch)
        assert replay.active is active
        if active:
            assert not replay.rows.any()
            replay.rows.fill_(1)
        n = batch.num_reqs
        replay.finish(
            torch.arange(n),
            torch.zeros(n, dtype=torch.int32),
            torch.zeros(64, dtype=torch.int32),
            2176,
        )
    assert calls == [(64, 30, 7, 2176)] * 2


def test_dspine_compact_replay_is_opt_in_and_separates_key(patched):
    from hcu_vllm_das.qwen4_gdn_replay import configure

    _, compute, _, _ = patched
    cfg = _replay_config()
    cfg.speculative_config = draft = spec("dflash", "hc_mix")
    draft.num_speculative_tokens = 7
    with pytest.raises(ValueError):
        configure(cfg)
    draft.draft_model_config.hf_config.architectures = ["Qwen4DSpine2DraftModel"]
    original = compute(draft)
    configure(cfg)
    assert draft._hcu_dspine_replay7 and not cfg.cache_config.use_replayssm
    assert compute(draft) != original


def test_dspine_compact_migration_and_readback():
    from hcu_vllm_das.dspine2.memory import ssm_slots
    from hcu_vllm_das.qwen4_replay7 import AlignedContext

    states = [torch.empty(8, 16) for _ in range(2)]
    base = torch.tensor([0, states[1].data_ptr(), 0, 0, states[0].data_ptr()])
    ctx = NS(
        state_base_addrs=base,
        state_conv_widths=torch.tensor([10, 0, 10, 3, 0]),
        state_group_indices=torch.tensor([1, 1, 0, 0, 0]),
        block_table_ptrs=torch.tensor([11, 22]),
        block_table_stride_req=9,
        aligned_state_indices=torch.tensor([[[4], [5]], [[6], [7]]]),
        num_accepted_tokens_out=torch.empty(2, dtype=torch.int32),
        compute_aligned_state_indices=lambda seq, n: ctx.aligned_state_indices[:, :n],
    )
    for name in (
        "block_strides",
        "elem_sizes",
        "inner_sizes",
        "dim_row_count",
        "dim_row_stride",
    ):
        setattr(ctx, "state_" + name, torch.arange(5))
    run = AlignedContext(ctx, [NS(kv_cache=(None, s)) for s in states])
    assert run.tables[:, 0].tolist() == [11, 22]
    assert (run.conv.num_states, run.temporal.num_states) == (3, 2)
    offsets = []
    for group in (run.conv, run.temporal):
        group.run_fused_precopy = lambda n, idx, src, bias, order: offsets.append(
            bias.tolist()
        )
    run.run_fused_precopy(2, None, None, torch.tensor([7, 3]), None)
    assert offsets == [[7, 3], [0, 0]]
    for ids, want in zip(
        run.compute_aligned_state_indices(None, 2), [[4, 1, 5], [6, 1, 7]]
    ):
        meta = NS(
            spec_state_indices_tensor=ids,
            non_spec_state_indices_tensor=torch.tensor([1]),
            spec_sequence_masks=torch.tensor([True, False, True]),
        )
        assert ssm_slots(meta, torch.tensor([8, 1, 3])).tolist() == want


def test_dspine_compact_mixed_accept_order(monkeypatch):
    from hcu_vllm_das.qwen4_gdn_replay import _Replay
    from hcu_vllm_das.qwen4_replay7 import CompactReplay

    replay = CompactReplay.__new__(CompactReplay)
    replay.rows = torch.ones(2, 4, 5)
    replay.begin(None)
    assert not replay.rows.any()
    replay.record(
        NS(
            num_spec_decodes=2,
            num_prefills=2,
            spec_sequence_masks_cpu=torch.tensor([False, True, False, True]),
        )
    )
    received = []
    monkeypatch.setattr(
        _Replay,
        "finish",
        lambda self, mapping, counts, *args: received.append(
            (mapping.tolist(), counts.tolist())
        ),
    )
    replay.finish(torch.tensor([3, 0, 1, 2]), torch.tensor([1, 7, 1, 8]), None, 2304)
    assert received == [([0, 2], [7, 8])]
    replay.begin(None)
    replay.record(NS(num_spec_decodes=0, num_prefills=2))
    replay.finish(torch.tensor([0, 1]), 0, None, 2304)
    assert len(received) == 1


def test_dspine_intermediate_prefill_commits_only_real_extension(monkeypatch):
    from hcu_vllm_das.qwen4_gdn_replay import _Replay
    from hcu_vllm_das.qwen4_replay7 import CompactReplay

    replay = CompactReplay.__new__(CompactReplay)
    replay.rows = torch.ones(2, 5, 5)
    received = []
    monkeypatch.setattr(
        _Replay,
        "finish",
        lambda self, mapping, counts, *args: received.append(
            (mapping.tolist(), counts.tolist())
        ),
    )
    # Plain prefill, intermediate extension, decode, final extension, padding.
    flags = torch.tensor([False, True, False, True, False]).numpy()
    replay.begin(NS(prefill_runs_as_decode_np=flags))
    replay.record(
        NS(
            num_spec_decodes=4,
            num_prefills=1,
            spec_sequence_masks_cpu=torch.tensor([False, True, True, True, True]),
        )
    )
    sampled = torch.tensor([0, 0, 7, 1, 0])
    mapping = torch.tensor([3, 0, 1, 2, -1])
    replay.finish(mapping, sampled, torch.zeros(5), 2304)
    assert received == [([0, 1, 2, -1], [1, 7, 1, 0])]
    assert sampled.tolist() == [0, 0, 7, 1, 0]
    replay.begin(NS(prefill_runs_as_decode_np=None))
    replay.record(NS(num_spec_decodes=5, num_prefills=0))
    replay.finish(mapping, sampled, torch.zeros(5), 2304)
    assert received[-1] == (mapping.tolist(), sampled.tolist())
