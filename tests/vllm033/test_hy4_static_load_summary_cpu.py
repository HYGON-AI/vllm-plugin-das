"""Calibration publishes measured logical counts separately from estimated balance."""
import json
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das import static_eplb_record as record
from hcu_vllm_das import static_eplb_runtime as runtime


def test_load_summary_keeps_per_layer_skew_when_rank_totals_look_balanced():
    load = torch.tensor([[10, 0, 0, 0], [0, 0, 6, 6]], dtype=torch.int32)
    rows = ((0, 1, 2, 0, 3, 1), (0, 2, 3, 1, 2, 3))
    summary = record.summarize_load(load, rows, num_ranks=2)
    assert summary['logical_expert_load'] == [[10, 0, 0, 0], [0, 0, 6, 6]]
    assert summary['identity_rank_load'] == [[10., 0.], [0., 12.]]
    assert summary['proposed_rank_load_estimate'] == [[5., 5.], [6., 6.]]
    assert summary['identity_max_over_mean_by_layer'] == [2., 2.]
    assert summary['proposed_max_over_mean_estimate_by_layer'] == [1., 1.]
    assert summary['proposed_load_is_measured'] is False
    assert torch.equal(load, torch.tensor([[10, 0, 0, 0], [0, 0, 6, 6]], dtype=torch.int32))


def test_empty_layer_has_finite_balance_summary():
    summary = record.summarize_load(torch.zeros(1, 4), ((0, 1, 2, 3),), num_ranks=2)
    assert summary['identity_max_over_mean_by_layer'] == [0.]
    assert summary['proposed_max_over_mean_estimate_by_layer'] == [0.]
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize('fp8_mega', [False, True], ids=['hy4', 'v41-fp8-megamoe'])
def test_calibration_flush_writes_observed_load_beside_map(tmp_path, monkeypatch, fp8_mega):
    from vllm import distributed

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    output = tmp_path / 'home/maps/map.json'
    if fp8_mega:
        cfg = NS(model_config=NS(model='/models/current', hf_config=NS(),
                                 quantization='hcu_dsv41_channel_fp8'),
                 kernel_config=NS(moe_backend='deep_gemm_mega_moe'))
    else:
        cfg = NS(model_config=NS(model='/models/current', hf_config=NS(
            model_type='hy_v4', hy4_standard_vl=True)))
    opts = NS(expert_map_record_path='~/maps/map.json', num_redundant_experts=2,
              record_step_interval=1)
    session = record.RecordSession(model=object(), cfg=cfg, options=opts,
        load=torch.tensor([[10, 0, 0, 0]], dtype=torch.int32),
        unpadded=[torch.tensor(0)], num_logical=4, num_groups=1,
        model_key='DeepseekV41LLMForCausalLM' if fp8_mega else 'HYV4ForCausalLM')
    group = NS(device_group=NS(rank=lambda: 0, size=lambda: 2))
    monkeypatch.setattr(distributed, 'get_ep_group', lambda: group)
    monkeypatch.setattr(distributed, 'get_node_count', lambda: 1)
    monkeypatch.setattr(record, 'propose_rows', lambda *a, **kw: ((0, 1, 2, 0, 3, 1),))
    session.step()
    assert session.writes == 1
    data = json.loads((output.parent / 'map.json.load.json').read_text())
    assert not (tmp_path / '~').exists()
    assert data['map_sha256'] == session.last_sha256 == sha256(output.read_bytes()).hexdigest()
    assert data['ep_rank0_steps'] == 1
    assert data['logical_expert_load'] == [[10, 0, 0, 0]]
    assert data['proposed_load_is_measured'] is False

    # A second run can reuse these artifacts, but neither artifact can be a marker.
    paths = dict(expert_map_record_path='~/maps/map.json', record_start_file='start')
    cfg.additional_config = {'hcu_static_eplb': paths}
    assert runtime.read_options(cfg).recording
    sidecar = output.parent / 'map.json.load.json'
    marker = tmp_path / 'finish'
    marker.hardlink_to(sidecar)
    paths['record_flush_file'] = str(marker)
    with pytest.raises(runtime.StaticEplbError, match='distinct calibration paths'):
        runtime._prepare_calibration_paths(cfg, runtime.read_options(cfg))
    del paths['record_flush_file']
    paths['record_start_file'] = '~/maps/./map.json.load.json'
    with pytest.raises(runtime.StaticEplbError, match='distinct calibration paths'):
        runtime.read_options(cfg)


@pytest.mark.parametrize('backend,writes_summary', [
    ('deep_gemm_mega_moe', True), ('deep_gemm', False),
])
def test_future_summary_as_flush_marker_is_backend_specific(tmp_path, backend, writes_summary):
    paths = dict(expert_map_record_path=str(tmp_path / 'map.json'),
                 record_start_file=str(tmp_path / 'start'),
                 record_flush_file=str(tmp_path / 'map.json.load.json'))
    cfg = NS(model_config=NS(quantization='hcu_dsv41_channel_fp8', hf_config=NS()),
             kernel_config=NS(moe_backend=backend), additional_config={'hcu_static_eplb': paths})
    if writes_summary:
        with pytest.raises(runtime.StaticEplbError, match='distinct calibration paths'):
            runtime.read_options(cfg)
    else:
        assert runtime.read_options(cfg).record_flush_file == paths['record_flush_file']
