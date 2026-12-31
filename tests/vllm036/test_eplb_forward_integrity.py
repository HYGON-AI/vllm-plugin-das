# SPDX-License-Identifier: Apache-2.0
"""Reject partial routing data and competing writers in static EPLB calibration."""
import json
from hashlib import sha256
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from hcu_vllm_das import static_eplb_record as record
from hcu_vllm_das.static_eplb_record import RecordSession


@pytest.fixture(params=['v41', 'hy4'])
def calibration(request, monkeypatch):
    if request.param == 'v41':
        from hcu_vllm_das.models.v41_pcp import HcuV41PcpForCausalLM as cls
    else:
        from hcu_vllm_das.models.hy4_standard.static import HYV4StandardStaticModel as cls

    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.do_not_compile = True
    session = RecordSession(
        model=model, cfg=NS(), options=NS(record_step_interval=2),
        load=torch.zeros(2, 4, dtype=torch.int32), unpadded=[torch.tensor(0)],
        num_logical=4, num_groups=1, model_key='model')
    model._hcu_static_eplb_session = session
    monkeypatch.setattr('vllm.forward_context.get_forward_context',
                        lambda: NS(attn_metadata={}))
    group = NS(cpu_group=None, device_group=NS(rank=lambda: 0, size=lambda: 1))
    monkeypatch.setattr('vllm.distributed.get_ep_group', lambda: group)
    publish = Mock(return_value='digest')
    monkeypatch.setattr(session, '_publish', publish)
    router = Mock()

    def native_forward(self, ids, positions, *args, **kwargs):
        session.load[0, 0].add_(session.unpadded[0])
        router()
        session.load[1, 0].add_(session.unpadded[0])
        return ids

    monkeypatch.setattr(cls.__base__, 'forward', native_forward)
    ids = torch.arange(1)
    return lambda: model.forward(ids, ids), session, router, publish


@pytest.mark.parametrize('terminal', [False, True])
def test_partial_forward_blocks_retry_and_publication(calibration, tmp_path, terminal):
    run, session, router, publish = calibration
    if terminal:
        session.flush_file = tmp_path / 'finish'
    run()
    error = RuntimeError('second layer failed')
    router.side_effect = error
    with pytest.raises(RuntimeError) as exc:
        run()
    assert exc.value is error
    assert session.steps == 1 and not session._finalized
    assert session.load[:, 0].tolist() == [2, 1]

    router.side_effect = None
    if terminal:
        session.flush_file.touch()
    for retry in (run, session.step, lambda: session.flush(terminal=terminal)):
        with pytest.raises(RuntimeError, match='failed forward'):
            retry()
    assert router.call_count == 2 and session.steps == 1
    publish.assert_not_called()


def test_failed_terminal_forward_releases_writer_without_finalizing(calibration, tmp_path):
    run, session, router, publish = calibration
    session.flush_file = tmp_path / 'finish'
    output = tmp_path / 'map.json'
    run()
    session._claim_writer(output)
    session.flush_file.touch()
    router.side_effect = RuntimeError('terminal failure')
    with pytest.raises(RuntimeError, match='terminal failure'):
        run()
    assert session.steps == 1 and not session._finalized
    with pytest.raises(RuntimeError, match='failed forward'):
        session.flush(terminal=True)
    publish.assert_not_called()
    replacement = _writer(output, 'replacement')
    replacement._claim_writer(output)
    replacement.close()


def test_completed_forward_allows_publication_retry(calibration):
    run, session, _, publish = calibration
    publish.side_effect = [OSError('write failed'), 'digest']
    run()
    with pytest.raises(OSError, match='write failed'):
        run()
    assert session.steps == 2
    assert session.flush() == 'digest'
    assert publish.call_args.args[0][:, 0].tolist() == [2, 2]


def _writer(path, name):
    cfg = NS(model_config=NS(model=name, quantization='hcu_dsv41_channel_fp8'),
             kernel_config=NS(moe_backend='deep_gemm_mega_moe'))
    options = NS(expert_map_record_path=str(path), num_redundant_experts=0)
    return RecordSession(
        model=None, cfg=cfg, options=options, load=torch.tensor([[2, 1]]),
        unpadded=[torch.tensor(0)], num_logical=2, num_groups=1, model_key='model')


def test_writer_excludes_competing_session_until_release(tmp_path, monkeypatch):
    output = tmp_path / 'map.json'
    output.write_text('previous run')
    summary = tmp_path / 'map.json.load.json'
    group = NS(device_group=NS(rank=lambda: 0, size=lambda: 1))
    monkeypatch.setattr('vllm.distributed.get_ep_group', lambda: group)
    monkeypatch.setattr('vllm.distributed.get_node_count', lambda: 1)
    monkeypatch.setattr(record, 'propose_rows', lambda *a, **kw: ((0, 1),))
    first, other = _writer(output, 'one'), _writer(output, 'two')
    write = record._atomic_write

    def interleave(path, raw):
        write(path, raw)
        if path == summary:
            scoped.setattr(record, '_atomic_write', write)
            with pytest.raises(RuntimeError, match='active writer'):
                other.flush()
            raise OSError('interrupted before map replacement')

    with monkeypatch.context() as scoped:
        scoped.setattr(record, '_atomic_write', interleave)
        with pytest.raises(OSError, match='before map replacement'):
            first.flush()
    assert first.writes == 0 and output.read_text() == 'previous run'
    with pytest.raises(RuntimeError, match='active writer'):
        other.flush()
    first.flush()
    with pytest.raises(RuntimeError, match='active writer'):
        other.flush()
    assert first.flush() == first.last_sha256 and first.writes == 2
    data = json.loads(summary.read_text())
    assert data['model_name'] == 'one'
    assert data['map_sha256'] == sha256(output.read_bytes()).hexdigest()

    first.close()
    assert other.flush(terminal=True) == other.last_sha256
    assert first.flush() is None and other.flush() is None
    assert json.loads(summary.read_text())['model_name'] == 'two'
    restart = _writer(output, 'restart')
    assert restart.flush(terminal=True) == restart.last_sha256
    assert json.loads(summary.read_text())['model_name'] == 'restart'


def _competing_ep_publish(rank, output):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=(output.parent / 'store').as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        group = NS(ranks=[0, 1], cpu_group=dist.group.WORLD, device_group=dist.group.WORLD)
        contender = _writer(output, 'other')
        message = 'active writer' if rank == 0 else 'publication failed on EP rank 0'
        with (patch('vllm.distributed.get_ep_group', return_value=group),
              patch('vllm.distributed.get_node_count', return_value=1),
              patch.object(record, 'propose_rows', return_value=((0, 1),)),
              pytest.raises(RuntimeError, match=message)):
            contender.flush(terminal=True)
        assert not contender._finalized and contender.writes == 0
    finally:
        dist.destroy_process_group()


def test_competing_process_reports_lock_failure_to_all_ep_ranks(tmp_path):
    output = tmp_path / 'map.json'
    owner = _writer(output, 'owner')
    owner._claim_writer(output)
    try:
        torch.multiprocessing.spawn(_competing_ep_publish, args=(output,), nprocs=2)
        assert not output.exists() and not output.with_name('map.json.load.json').exists()
    finally:
        owner.close()


def test_writer_lock_cannot_be_a_start_marker(tmp_path):
    from hcu_vllm_das import static_eplb_runtime as runtime

    output = tmp_path / 'map.json'
    cfg = NS(additional_config={'hcu_static_eplb': {
        'expert_map_record_path': str(output),
        'record_start_file': str(record.writer_lock_path(output))}})
    with pytest.raises(runtime.StaticEplbError, match='distinct calibration paths'):
        runtime.read_options(cfg)
