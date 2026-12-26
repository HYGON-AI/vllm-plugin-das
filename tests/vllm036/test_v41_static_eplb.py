# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for static EPLB composed with the official FP4/SWA owner.

Device kernels, distributed membership and heavyweight outer allocation are
explicit doubles. Native constructor namespaces and admission run as source.
"""
from types import SimpleNamespace as NS

import pytest
import torch

from replay_v41_static_eplb import CASES
from test_fp4_full_chain import chain
from test_dsv41_megamoe_cpu import mega_config
from hcu_vllm_das import fp4_indexer
from hcu_vllm_das import static_eplb_runtime as runtime
from hcu_vllm_das.models import v41_pcp as models
from hcu_vllm_das.moe import dsv41_megamoe as mega
from hcu_vllm_das.moe.dsv41_deepgemm import HcuDSV41DeepGemmMethod


@pytest.mark.parametrize('name,case', CASES, ids=[name for name, _ in CASES])
def test_existing_static_eplb_contracts(name, case):
    case()


def test_terminal_calibration_flush_excludes_the_finalizing_request(monkeypatch, tmp_path):
    import vllm.forward_context
    from hcu_vllm_das.static_eplb_record import RecordSession

    monkeypatch.setattr(vllm.forward_context, 'get_forward_context',
                        lambda: NS(attn_metadata=object()))
    start, finish = tmp_path / 'start', tmp_path / 'flush'
    counter = torch.zeros((), dtype=torch.int32)
    session = RecordSession(
        model=None, cfg=None, options=NS(record_start_file=str(start),
                                        record_flush_file=str(finish)),
        load=None, unpadded=[counter], num_logical=384, num_groups=1, model_key='model',
    )
    calls = []
    monkeypatch.setattr(session, 'flush', lambda *, terminal: calls.append((session.steps, terminal)))
    assert not session.prepare(64) and int(counter) == 0
    start.touch()
    assert session.prepare(64) and int(counter) == 64
    session.step()
    assert session.steps == 1 and not calls

    start.unlink()
    finish.touch()
    # Zero local rows must still participate in the final EP reduction.
    assert session.prepare(0) and int(counter) == 0
    session.step()
    assert calls == [(1, True)]
    assert not session.prepare(64) and int(counter) == 0


def test_markerless_periodic_calibration_skips_marker_broadcast(monkeypatch):
    import vllm.forward_context
    from hcu_vllm_das.static_eplb_record import RecordSession

    context = NS(attn_metadata=None)
    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "broadcast",
                        lambda *a, **kw: pytest.fail("unexpected marker broadcast"))
    session = RecordSession(model=None, cfg=None, options=NS(record_step_interval=2),
                            load=None, unpadded=[torch.tensor(0)], num_logical=2,
                            num_groups=1, model_key="model")
    writes = []
    monkeypatch.setattr(session, "flush", lambda: writes.append(session.steps))
    assert not session.prepare(8)  # Exclude profiling without attention metadata.
    context.attn_metadata = {}
    for rows in (0, 3, 1, 0):
        assert session.prepare(rows)
        assert session.unpadded[0].item() == rows
        session.step()
    assert writes == [1, 2]


def _run_terminal_flush_race(rank, directory, marker_created):
    from datetime import timedelta
    from pathlib import Path
    from unittest.mock import patch

    import torch.distributed as dist
    from hcu_vllm_das.static_eplb_record import RecordSession

    dist.init_process_group("gloo", init_method=(directory / "store").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        finish = directory / "finish"
        group = NS(rank_in_group=rank, ranks=[0, 1], cpu_group=dist.group.WORLD)
        session = RecordSession(
            model=None, cfg=None, options=NS(record_flush_file=str(finish)),
            load=None, unpadded=[torch.zeros((), dtype=torch.int32)],
            num_logical=384, num_groups=1, model_key="model",
        )
        original_stat = Path.stat

        def observe_marker(path, *args, **kwargs):
            try:
                return original_stat(path, *args, **kwargs)
            except FileNotFoundError:
                if rank == 0 and path == finish:
                    finish.touch()
                    marker_created.set()
                raise

        with patch("vllm.distributed.get_ep_group", return_value=group), \
                patch("vllm.forward_context.get_forward_context",
                      return_value=NS(attn_metadata=object())), \
                patch.object(Path, "stat", observe_marker):
            if rank == 1:
                assert marker_created.wait(30)
            rows = 64 if rank == 0 else 0
            if session.prepare(rows):
                session.step()
            assert not session._finalized
            assert session.prepare(rows)
            assert int(session.unpadded[0]) == 0
            participants = torch.ones(1)
            with patch.object(session, "flush", side_effect=lambda **kw: dist.all_reduce(participants)):
                session.step()
            assert participants.item() == 2
            assert not session.prepare(rows)
    finally:
        dist.destroy_process_group()


def test_two_ep_ranks_finalize_on_same_forward(tmp_path):
    mp = torch.multiprocessing
    marker_created = mp.get_context("spawn").Event()
    mp.spawn(_run_terminal_flush_race, args=(tmp_path, marker_created), nprocs=2)


def _check_publication_retry(rank, directory, session, terminal, failure):
    import torch.distributed as dist

    def publish():
        # A terminal forward must not contribute tokens. Periodic retries
        # publish the cumulative load including the next sampled forward.
        assert session.prepare(1)
        session.load[0, rank] += session.unpadded[0]
        session.step()

    if rank == 0:
        with pytest.raises(IsADirectoryError) as error:
            publish()
        output = directory / "map.json"
        summary = directory / "map.json.load.json"
        blocked = summary if failure == "summary" else output
        assert error.value.filename2 == str(blocked)
        if failure == "summary":
            assert output.read_text() == "previous map"
        else:
            assert summary.is_file()  # The map failed after the summary was written.
        blocked.rmdir()
    else:
        with pytest.raises(RuntimeError, match="publication failed on EP rank 0"):
            publish()
    assert not session._finalized
    assert session.writes == 0 and session.last_sha256 is None
    dist.barrier()
    publish()
    assert session._finalized == terminal
    assert session.writes == int(rank == 0)


def _check_marker_failure(rank, session, marker, code):
    from pathlib import Path
    from unittest.mock import patch

    # Inject at stat() so this also works in root containers.
    original_stat = Path.stat

    def fail_marker(path, *args, **kwargs):
        if path in (session.start_file, session.flush_file):
            assert rank == 0, "only the EP leader may inspect markers"
        if path == marker:
            raise OSError(code, "injected marker failure", str(path))
        return original_stat(path, *args, **kwargs)

    with patch.object(Path, "stat", fail_marker):
        with pytest.raises(RuntimeError, match="marker read failed on EP rank 0") as error:
            session.prepare(1)
    if rank == 0:
        assert error.value.__cause__.errno == code
    assert not session._flush_requested and not session._finalized


def _check_periodic_marker_retry(rank, directory, session):
    import errno
    import torch.distributed as dist

    def sample(rows):
        assert session.prepare(rows)
        session.load[0, rank] += session.unpadded[0]
        session.step()

    sample(1)
    output = directory / "map.json"
    previous = output.read_bytes()
    for code in (errno.EIO, errno.EACCES):
        _check_marker_failure(rank, session, session.start_file, code)
        assert session.steps == 1 and session.writes == int(rank == 0)
        assert session.load.sum().item() == 1
        assert output.read_bytes() == previous
    if rank == 0:
        session.start_file.unlink()
    dist.barrier()
    assert not session.prepare(1)
    assert session.steps == 1
    if rank == 0:
        session.start_file.touch()
    # Rank 0 must join the second publication despite receiving no rows.
    sample(rank)
    assert session.steps == 1 + rank
    assert session.writes == (2 if rank == 0 else 0)


def _run_calibration_retry(rank, directory, mode, failure):
    import errno
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist
    from hcu_vllm_das.static_eplb_record import RecordSession

    dist.init_process_group("gloo", init_method=(directory / "store").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        start, finish = directory / "start", directory / "finish"
        group = NS(rank_in_group=rank, ranks=[0, 1], cpu_group=dist.group.WORLD,
                   device_group=dist.group.WORLD)
        cfg = NS(model_config=NS(model="test", hf_config=NS(), quantization="hcu_dsv41_channel_fp8"),
                 kernel_config=NS(moe_backend="deep_gemm_mega_moe"))
        terminal = mode == "terminal"
        settings = {"record_start_file": str(start),
                    "expert_map_record_path": str(directory / "map.json")}
        if terminal:
            settings["record_flush_file"] = str(finish)
        else:
            settings["record_step_interval"] = 1
        cfg.additional_config = {"hcu_static_eplb": settings}
        options = runtime.read_options(cfg)
        session = RecordSession(model=None, cfg=cfg, options=options,
                                load=torch.zeros((1, 2), dtype=torch.int32),
                                unpadded=[torch.tensor(0)], num_logical=2, num_groups=1,
                                model_key="model")
        with patch("vllm.distributed.get_ep_group", return_value=group), \
                patch("vllm.distributed.get_node_count", return_value=1), \
                patch("vllm.forward_context.get_forward_context", return_value=NS(attn_metadata={})):
            if not terminal and failure == "marker":
                _check_periodic_marker_retry(rank, directory, session)
                return
            if not terminal:
                _check_publication_retry(rank, directory, session, terminal, failure)
                return
            if failure == "empty":
                assert session.prepare(1)
                with pytest.raises(ValueError, match="no routed tokens across the EP group"):
                    session.step()
                assert session.steps == session.writes == 0
                if rank == 0:
                    assert (directory / "map.json").read_text() == "previous map"
                    assert not (directory / "map.json.load.json").exists()
                    finish.unlink()
                    start.touch()
                dist.barrier()
            # Only the non-writer rank receives a sample. Its load must be
            # included before the writer decides whether this run is empty.
            if session.prepare(rank):
                session.load[0, 1] += session.unpadded[0]
                session.step()
            dist.barrier()
            if failure == "marker":
                # Rank 0 has no local rows but must still decide for both ranks.
                for marker, code in ((finish, errno.EACCES), (start, errno.EIO)):
                    _check_marker_failure(rank, session, marker, code)
                    if rank == 0:
                        assert (directory / "map.json").read_text() == "previous map"
                    assert session.steps == rank and session.writes == 0
                    assert session.load.tolist() == [[0, rank]]
                # A normal forward after recovery must resume accumulation.
                if session.prepare(rank):
                    session.load[0, 1] += session.unpadded[0]
                    session.step()
                dist.barrier()
            if rank == 0:
                finish.touch()
            if failure in ("summary", "map"):
                _check_publication_retry(rank, directory, session, terminal, failure)
            else:
                assert session.prepare(0)
                session.step()
            assert not session.prepare(1)
            assert session.writes == int(rank == 0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode,failure", [
    ("terminal", "empty"), ("terminal", "marker"),
    ("terminal", "summary"), ("terminal", "map"),
    ("periodic", "summary"), ("periodic", "map"), ("periodic", "marker"),
])
def test_calibration_failure_can_retry_on_every_rank(tmp_path, mode, failure):
    import json
    from hashlib import sha256

    if failure == "empty":
        (tmp_path / "finish").touch()
    else:
        (tmp_path / "start").touch()
    if failure == "summary":
        (tmp_path / "map.json.load.json").mkdir()
    output = tmp_path / "map.json"
    if failure == "map":
        output.mkdir()
    else:
        output.write_text("previous map")
    torch.multiprocessing.spawn(_run_calibration_retry, args=(tmp_path, mode, failure), nprocs=2)
    summary = json.loads((tmp_path / "map.json.load.json").read_text())
    if mode == "periodic" and failure == "marker":
        assert summary["ep_rank0_steps"] == 1
        assert summary["logical_expert_load"] == [[1, 2]]
    elif mode == "periodic":
        assert summary["ep_rank0_steps"] == 2
        assert summary["logical_expert_load"] == [[2, 2]]
    else:
        assert summary["ep_rank0_steps"] == 0  # Only EP rank 1 sampled this forward.
        assert summary["logical_expert_load"] == [[0, 2 if failure == "marker" else 1]]
    assert summary["map_sha256"] == sha256(output.read_bytes()).hexdigest()


def _run_calibration_startup(rank, directory):
    import errno
    from datetime import timedelta
    from pathlib import Path
    from unittest.mock import patch

    import torch.distributed as dist
    from replay_v41_static_eplb import LOGICAL, ModelDouble, cfg

    dist.init_process_group("gloo", init_method=(directory / "store").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=45))
    try:
        group = NS(rank_in_group=rank, ranks=[0, 1], cpu_group=dist.group.WORLD,
                   device_group=dist.group.WORLD)
        original_stat = Path.stat
        output = directory / "map.json"
        summary = directory / "map.json.load.json"
        start, finish = directory / "start", directory / "finish"
        checked = set()

        def guarded_stat(path, *args, **kwargs):
            if path in (output, summary, start, finish):
                checked.add(path)
                if rank != 0 or path == failed_path:
                    raise PermissionError(errno.EACCES, "no calibration access", str(path))
            return original_stat(path, *args, **kwargs)

        for markers in ({}, {"record_start_file": "~/start"},
                        {"record_start_file": "~/start", "record_flush_file": "~/finish"}):
            config = cfg(expert_map_record_path="~/map.json", **markers)
            config.model_config.quantization = "hcu_dsv41_channel_fp8"
            config.kernel_config.moe_backend = "deep_gemm_mega_moe"
            model = ModelDouble(NS(layer_map=lambda _: tuple(range(LOGICAL))))
            model.num_physical_experts = LOGICAL
            model.num_redundant_experts = 0
            checked.clear()
            failed_path = start if markers else summary
            with (patch.dict("os.environ", HOME=str(directory)),
                  patch("vllm.distributed.get_ep_group", return_value=group),
                  patch("vllm.model_executor.models.interfaces.get_mixture_of_experts_model",
                        return_value=model),
                  patch.object(runtime, "resolve_model_key", return_value="model"),
                  patch.object(Path, "stat", guarded_stat),
                  patch.object(dist, "broadcast", wraps=dist.broadcast) as broadcast):
                # Parsing can run repeatedly before all ranks have joined EP.
                with patch.object(Path, "expanduser", side_effect=AssertionError):
                    assert runtime.enabled(config)
                    assert runtime.read_options(config).recording
                assert not checked and not broadcast.called
                error = PermissionError if rank == 0 else runtime.StaticEplbError
                message = "no calibration access" if rank == 0 else "failed on EP rank 0"
                with pytest.raises(error, match=message):
                    runtime.install_routing(model, config)
                assert runtime.record_session(model) is None
                assert model.layers[0].eplb_state.expert_load_view is None
                assert broadcast.call_count == 1

                # Only the writer regains access. Installing twice must not
                # check the paths again or enter another collective.
                failed_path = None
                checked.clear()
                session = runtime.install_routing(model, config)
                expected = {output, summary} | {directory / name[2:] for name in markers.values()}
                assert checked == (expected if rank == 0 else set())
                if rank == 0:
                    assert session.options.expert_map_record_path == str(output)
                    assert session.start_file == (start if markers else None)
                checked.clear()
                assert runtime.install_routing(model, config) is session
                assert not checked and broadcast.call_count == 2
    finally:
        dist.destroy_process_group()


def test_only_ep_writer_checks_calibration_paths_and_all_ranks_can_retry(tmp_path):
    torch.multiprocessing.spawn(_run_calibration_startup, args=(tmp_path,), nprocs=2)


def test_padding_only_forward_counts_local_step_without_routed_tokens(tmp_path, monkeypatch):
    import vllm.forward_context
    from replay_v41_static_eplb import recording_session

    _, session = recording_session(str(tmp_path / "map.json"))
    context = NS(attn_metadata={}, is_padding=torch.ones(1, dtype=torch.bool))
    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: context)
    session.unpadded[0].fill_(1)
    assert session.prepare(1)
    assert session.unpadded[0].item() == 0
    session.step()
    assert session.steps == 1
    assert session.load.count_nonzero().item() == 0


@pytest.mark.parametrize("first,second", [
    ("expert_map_record_path", "record_start_file"),
    ("expert_map_record_path", "record_flush_file"),
    ("record_start_file", "record_flush_file"),
])
@pytest.mark.parametrize("alias", ["dot", "parent", "relative", "home", "symlink", "hardlink"])
def test_calibration_paths_reject_aliases(tmp_path, monkeypatch, first, second, alias):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "subdir").mkdir()
    paths = dict(expert_map_record_path="map", record_start_file="start", record_flush_file="finish")
    target = tmp_path / "marker"
    paths[first] = str(target)
    if alias == "symlink":
        (tmp_path / "link").symlink_to(target)  # Also covers a not-yet-created marker.
        paths[second] = "link"
    elif alias == "hardlink":
        target.touch()
        (tmp_path / "link").hardlink_to(target)
        paths[second] = "link"
    else:
        paths[second] = {"dot": f"{tmp_path}/./marker", "parent": "subdir/../marker", "relative": "marker",
                         "home": "~/marker"}[alias]
    config = NS(additional_config={"hcu_static_eplb": paths})
    with pytest.raises(runtime.StaticEplbError, match="distinct calibration paths"):
        runtime._prepare_calibration_paths(config, runtime.read_options(config))


def test_periodic_calibration_rejects_map_as_start_marker(tmp_path):
    paths = dict(expert_map_record_path=str(tmp_path / "map"), record_start_file=f"{tmp_path}/./map")
    with pytest.raises(runtime.StaticEplbError, match="distinct calibration paths"):
        runtime.read_options(NS(additional_config={"hcu_static_eplb": paths}))


def static_config(cfg, *, recording=False):
    cfg.additional_config = {'hcu_static_eplb': {
        'num_redundant_experts': 32,
        'static_dispatch_policy': 'locality_fair',
        'expert_map_record_path' if recording else 'expert_map_path': '/tmp/expert_map.json',
    }}
    cfg.model_config.hf_config.n_routed_experts = 384
    cfg.parallel_config.prefill_context_parallel_size = 8
    cfg.parallel_config.enable_expert_parallel = True
    cfg.parallel_config.enable_elastic_ep = False
    cfg.parallel_config.all2all_backend = 'deepep_high_throughput'
    cfg.parallel_config.use_ubatching = False
    cfg.parallel_config.worker_cls = 'auto'
    cfg.parallel_config.expert_placement_strategy = 'linear'
    cfg.attention_config.backend = None
    cfg.kernel_config.moe_backend = 'deep_gemm'
    cfg.cache_config.swa_bounded_replay = True
    return cfg


@pytest.mark.parametrize('recording', [False, True])
@pytest.mark.parametrize('policy', ['nearest', 'locality_fair'])
def test_static_eplb_rejects_round_robin_placement_before_moe_construction(
        chain, recording, policy):
    cfg = static_config(chain.cfg, recording=recording)
    cfg.parallel_config.expert_placement_strategy = 'round_robin'
    cfg.additional_config['hcu_static_eplb']['static_dispatch_policy'] = policy
    with pytest.raises(runtime.StaticEplbError, match='--expert-placement-strategy linear'):
        runtime.moe_eplb_kwargs(cfg, 'model.layers.0.ffn.experts')


@pytest.mark.parametrize('recording', [False, True], ids=['deploy', 'calibrate'])
@pytest.mark.parametrize('filter_weights', [False, True], ids=['unfiltered', 'filtered'])
def test_static_eplb_ep_weight_filter(chain, monkeypatch, recording, filter_weights):
    cfg = static_config(chain.cfg, recording=recording)
    cfg.parallel_config.enable_ep_weight_filter = filter_weights
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    if filter_weights and not recording:
        with pytest.raises(runtime.StaticEplbError, match='--enable-ep-weight-filter'):
            runtime.moe_eplb_kwargs(cfg, 'model.layers.0.ffn.experts')
    else:
        assert runtime.moe_eplb_kwargs(cfg, 'model.layers.0.ffn.experts') == {
            'enable_eplb': True,
            'num_redundant_experts': 0 if recording else 32,
        }


@pytest.mark.parametrize('load_format,allowed', [
    ('sharded_state', False), ('runai_streamer_sharded', False), ('tensorizer', False),
    ('auto', True), ('safetensors', True), ('runai_streamer', True),
])
@pytest.mark.parametrize('recording', [True, False], ids=['calibrate', 'deploy'])
def test_static_eplb_loader_admission(chain, monkeypatch, load_format, allowed, recording):
    cfg = static_config(chain.cfg, recording=recording)
    cfg.load_config = NS(load_format=load_format)
    cfg.additional_config['hcu_static_eplb']['num_redundant_experts'] = 0
    cfg.model_config.quantization = 'hcu_dsv41_channel_fp8'
    cfg.kernel_config.moe_backend = 'deep_gemm_mega_moe'
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    if allowed:
        assert runtime.validate_config(cfg)
    else:
        with pytest.raises(runtime.StaticEplbError, match=f'--load-format {load_format}'):
            runtime.moe_eplb_kwargs(cfg, 'model.layers.0.ffn.experts')


@pytest.mark.parametrize('load_format', ['sharded_state', 'runai_streamer_sharded'])
@pytest.mark.parametrize('recording', [True, False], ids=['calibrate', 'deploy'])
def test_sharded_loader_rejected_before_reading_experts(chain, monkeypatch, load_format, recording):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import get_model_loader, utils

    # TP1/PP1/PCP8 gives all eight EP ranks the same TP/PP shard key.
    # Keep the usual 32 proposed replicas: calibration still loads 48 of
    # the 384 original experts per rank, so a wrong shard fits exactly.
    cfg = static_config(chain.cfg, recording=recording)
    cfg.load_config = LoadConfig(load_format=load_format)
    cfg.model_config.dtype = torch.float32
    cfg.model_config.quantization = 'hcu_dsv41_channel_fp8'
    cfg.kernel_config.moe_backend = 'deep_gemm_mega_moe'
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '1')
    monkeypatch.setattr(utils, 'get_model_architecture',
                        lambda _: (models.HcuV41PcpForCausalLM, 'DeepseekV41ForCausalLM'))
    loader = get_model_loader(cfg.load_config)
    monkeypatch.setattr(loader, 'load_weights', lambda *args, **kwargs: pytest.fail(
        'static EPLB must reject pre-sharded weights before reading any shard'))
    with pytest.raises(runtime.StaticEplbError, match=f'--load-format {load_format}'):
        loader.load_model(cfg, cfg.model_config)


@pytest.mark.parametrize('snapshot', ['marked', 'legacy', 'logical'])
@pytest.mark.parametrize('recording', [False, True], ids=['deploy', 'calibrate'])
def test_tensorizer_load_model_refuses_static_eplb(chain, monkeypatch, tmp_path, snapshot, recording):
    from contextlib import closing
    from replay_v41_static_eplb import write_map
    from vllm.model_executor.model_loader import tensorizer_loader, utils

    serializer = pytest.importorskip('tensorizer').TensorSerializer
    weights = tmp_path / 'model.tensors'
    with closing(serializer(str(weights))) as writer:
        if snapshot == 'marked':
            module = torch.nn.Linear(1, 1)
            module.register_buffer('vllm_tensorized_marker', torch.tensor([1]))
            writer.write_module(module)
        else:
            writer.write_state_dict({'0': torch.tensor(7.), '48': torch.tensor(11.)})

    cfg = static_config(chain.cfg, recording=recording)
    sidecar = cfg.additional_config['hcu_static_eplb']
    sidecar['num_redundant_experts'] = 0
    if not recording:
        row = list(range(384))
        row[0], row[48] = row[48], row[0]
        sidecar['expert_map_path'] = write_map(
            tmp_path, num_moe_layers=1, num_logical_experts=384,
            num_physical_experts=384, num_redundant_experts=0, physical_to_logical_map=[row])
    cfg.device_config = NS(device=torch.device('cpu'))
    cfg.quant_config = None
    cfg.model_config.dtype = torch.float32
    cfg.model_config.quantization = 'hcu_dsv41_channel_fp8'
    cfg.kernel_config.moe_backend = 'deep_gemm_mega_moe'
    cfg.load_config = NS(device=None, load_format='tensorizer', model_loader_extra_config={
        'tensorizer_config': {'tensorizer_uri': str(weights), 'vllm_tensorized': snapshot == 'legacy'}})
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '1')
    # Select the owned model while keeping both Core Tensorizer branches and
    # the real model's configuration guard in the loading path.
    def architecture(_):
        return models.HcuV41PcpForCausalLM, 'DeepseekV41ForCausalLM'

    monkeypatch.setattr(tensorizer_loader, 'get_model_architecture', architecture)
    monkeypatch.setattr(utils, 'get_model_architecture', architecture)
    loader = tensorizer_loader.TensorizerLoader(cfg.load_config)
    assert tensorizer_loader.is_vllm_tensorized(loader.tensorizer_config) == (snapshot != 'logical')
    with pytest.raises(runtime.StaticEplbError, match='--load-format tensorizer'):
        loader.load_model(cfg, cfg.model_config)


@pytest.mark.parametrize('recording,replay,skip_padding,allowed', [
    (True, True, None, True),
    (True, True, '1', True),
    (True, True, '0', False),
    (True, False, '0', True),
    (False, True, '0', True),
])
def test_static_eplb_swa_replay_calibration_padding(
        chain, monkeypatch, recording, replay, skip_padding, allowed):
    cfg = static_config(chain.cfg, recording=recording)
    cfg.cache_config.swa_bounded_replay = replay
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    if skip_padding is None:
        monkeypatch.delenv('VLLM_MOE_SKIP_PADDING', raising=False)
    else:
        monkeypatch.setenv('VLLM_MOE_SKIP_PADDING', skip_padding)
    if not allowed:
        with pytest.raises(runtime.StaticEplbError, match='VLLM_MOE_SKIP_PADDING=1'):
            runtime.validate_config(cfg)
    else:
        assert runtime.validate_config(cfg)


@pytest.mark.parametrize('fp4', [False, True])
@pytest.mark.parametrize('static', [False, True])
def test_outer_selects_composed_constructor(chain, monkeypatch, fp4, static):
    cfg = static_config(chain.cfg)
    if not static:
        cfg.additional_config = {}
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '1')
    if not fp4:
        cfg.attention_config.resolve_indexer_kv_dtype = lambda _: 'fp8'
    from hcu_adapter.kernels import pcp_fork
    from hcu_vllm_das import inverse_rope_pcp, v41_pcp_activation
    monkeypatch.setattr(v41_pcp_activation, 'check_health', lambda: None)
    monkeypatch.setattr(inverse_rope_pcp, '_state', object())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 3)
    attention_cls = fp4_indexer.Fp4PcpAttention if fp4 else pcp_fork.build_classes()['attention']
    calls = []
    device_calls = []

    def qualify(device):
        assert len(calls) == 1
        device_calls.append(device)

    monkeypatch.setattr(inverse_rope_pcp, 'prepare_worker_device', qualify)

    def constructor(name):
        def init(self, *, vllm_config, prefix):
            torch.nn.Module.__init__(self)
            self.attn = attention_cls.__new__(attention_cls)
            torch.nn.Module.__init__(self.attn)
            calls.append((name, vllm_config, prefix))
        return init

    for name in ('_OUTER_INIT', '_EPLB_OUTER_INIT', '_FP4_OUTER_INIT', '_FP4_EPLB_OUTER_INIT'):
        monkeypatch.setattr(models, name, constructor(name))
    outer = models.HcuV41PcpForCausalLM(vllm_config=cfg, prefix='target')
    expected = ('_FP4_EPLB_OUTER_INIT' if static else '_FP4_OUTER_INIT') if fp4 else (
        '_EPLB_OUTER_INIT' if static else '_OUTER_INIT')
    assert calls == [(expected, cfg, 'target')]
    assert device_calls == [torch.device('cuda', 3)]
    assert outer._hcu_static_eplb_config is (cfg if static else None)


@pytest.mark.parametrize('mode,admitted', [('stock', True), ('native', False)])
@pytest.mark.parametrize('provider_bound', [False, True])
def test_outer_skips_inverse_rope_on_core_attention(chain, monkeypatch, mode, admitted,
                                                   provider_bound):
    from hcu_adapter.kernels import pcp_fork
    from hcu_vllm_das import inverse_rope_pcp, inverse_rope_policy, v41_pcp_activation

    cfg = static_config(chain.cfg)
    cfg.additional_config = {}
    cfg.attention_config.resolve_indexer_kv_dtype = lambda _: 'fp8'
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '1')
    monkeypatch.setattr(v41_pcp_activation, 'check_health', lambda: None)
    monkeypatch.setattr(inverse_rope_policy, 'selected_mode', lambda: 'hcu')
    monkeypatch.setattr(inverse_rope_pcp, '_state', object() if provider_bound else None)
    monkeypatch.setattr(pcp_fork, 'selected_mode', lambda: mode)
    monkeypatch.setattr(models, 'validate_config', lambda _: admitted)
    monkeypatch.setattr(models, 'use_host_target', lambda _: False)
    monkeypatch.setattr(models, 'check_native_contract', lambda: None)
    monkeypatch.setattr(models.native, '_select_dsv4_attn_cls', lambda _: torch.nn.Identity)
    monkeypatch.setattr(torch.cuda, 'current_device',
                        lambda: pytest.fail('Core attention should not query a GPU for inverse RoPE'))

    def construct(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.attn = models.select_attention(vllm_config)()

    monkeypatch.setattr(models, '_OUTER_INIT', construct)
    monkeypatch.setattr(models.native_vl.DeepseekV41ForCausalLM, '__init__', construct)
    outer = models.HcuV41PcpForCausalLM(vllm_config=cfg)
    assert isinstance(outer.attn, torch.nn.Identity)


def test_fp4_static_namespaces_preserve_native_and_swa(chain, monkeypatch):
    cfg = static_config(chain.cfg)
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    assert runtime.validate_config(cfg)
    namespace = models._FP4_EPLB_DECODER_INIT.__globals__
    assert namespace['DeepseekV4MoE'] is models.HcuV41EplbMoE
    assert namespace['RocmEngram'] is models.HcuV41PcpEngram
    assert namespace['_select_dsv4_attn_cls'](cfg) is fp4_indexer.Fp4PcpAttention
    assert models._FP4_EPLB_BACKBONE_INIT.__globals__['DeepseekV4DecoderLayer'] is (
        models.HcuV41Fp4EplbDecoderLayer)
    assert models.HcuV41Fp4EplbLLM.model_cls is models.HcuV41Fp4EplbBackbone
    assert models._FP4_EPLB_OUTER_INIT.__globals__['DeepseekV41LLMForCausalLM'] is (
        models.HcuV41Fp4EplbLLM)
    assert models.HcuV41Fp4EplbBackbone._decoder_replay_supported is (
        models.HcuV41PcpBackbone._decoder_replay_supported)
    backbone = NS(start_layer=0, end_layer=40, use_sequence_parallel=False,
                  config=NS(num_hidden_layers=40, engram_layer_ids=[]))
    assert models.HcuV41Fp4EplbBackbone._decoder_replay_supported(backbone, cfg, 36)
    assert models.native.DeepseekV4DecoderLayer.__init__.__globals__['DeepseekV4MoE'] is (
        models.native.DeepseekV4MoE)
    assert models._BASE_MOE_NATIVE.__globals__['FusedMoEFactory'] is (
        models.native_v4.FusedMoEFactory)


def test_fp4_static_keeps_swa_refusals(chain, monkeypatch):
    cfg = static_config(chain.cfg)
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    backbone = NS(start_layer=0, end_layer=40, use_sequence_parallel=True,
                  config=NS(num_hidden_layers=40, engram_layer_ids=[]))
    assert not models.HcuV41Fp4EplbBackbone._decoder_replay_supported(backbone, cfg, 36)


@pytest.mark.parametrize('field,value', [
    ('speculative_config', NS(method='dspark', num_speculative_tokens=5,
                              enable_adaptive_verification=False)),
    ('kv_transfer_config', object()),
])
def test_composed_scope_rejects_unported_features(chain, monkeypatch, field, value):
    cfg = static_config(chain.cfg)
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('recording,physical', [(False, 416), (True, 384)])
@pytest.mark.parametrize('backend,method_cls', [
    ('deep_gemm', HcuDSV41DeepGemmMethod),
    ('deep_gemm_mega_moe', mega.HcuDSV41MegaMoEMethod),
])
def test_fp8_accepts_static_physical_capacity(chain, monkeypatch, recording, physical, backend, method_cls):
    cfg = static_config(chain.cfg, recording=recording)
    cfg.kernel_config.moe_backend = backend
    cfg.model_config.quantization = 'hcu_dsv41_channel_fp8'
    _, moe = mega_config()
    moe.max_num_tokens = 32768
    moe.num_experts = physical
    moe.num_local_experts = physical // 8
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    monkeypatch.setattr(mega, 'get_current_vllm_config', lambda: cfg)
    method = method_cls(None, None, moe, 'model.layers.0.ffn.experts')
    assert method.supports_eplb
    assert method.moe.num_experts == physical
    assert method.moe.num_local_experts == physical // 8


def test_fp8_mega_static_rejects_pcp4(chain, monkeypatch):
    cfg = static_config(chain.cfg)
    cfg.kernel_config.moe_backend = 'deep_gemm_mega_moe'
    cfg.model_config.quantization = 'hcu_dsv41_channel_fp8'
    cfg.parallel_config.prefill_context_parallel_size = 4
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    with pytest.raises(runtime.StaticEplbError, match='owned DeepGEMM'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('physical,global_eplb', [(384, False), (408, False), (416, True)])
def test_deepgemm_rejects_mismatched_or_dynamic_placement(chain, monkeypatch, physical, global_eplb):
    cfg = static_config(chain.cfg)
    _, moe = mega_config()
    moe.num_experts = physical
    cfg.parallel_config.enable_eplb = global_eplb
    monkeypatch.setattr(mega, 'get_current_vllm_config', lambda: cfg)
    with pytest.raises(ValueError):
        HcuDSV41DeepGemmMethod(None, None, moe, 'model.layers.0.ffn.experts')


def test_weight_fanout_precedes_native_loading(monkeypatch):
    outer = models.HcuV41PcpForCausalLM.__new__(models.HcuV41PcpForCausalLM)
    torch.nn.Module.__init__(outer)
    cfg = object()
    outer._hcu_static_eplb_config = cfg
    calls = []
    monkeypatch.setattr(runtime, 'bind_placement', lambda model, config: calls.append('bind'))

    def native_load(self, weights):
        calls.append(('load', weights))
        return {'loaded'}

    monkeypatch.setattr(models.native_vl.DeepseekV41ForCausalLM, 'load_weights', native_load)
    assert outer.load_weights('checkpoint') == {'loaded'}
    assert calls == ['bind', ('load', 'checkpoint')]


def test_factory_context_resets_after_constructor_failure(chain, monkeypatch):
    cfg = static_config(chain.cfg)

    def fail(self, *args, **kwargs):
        assert models._MOE_CONFIG.get() is cfg
        raise RuntimeError('allocation failed')

    monkeypatch.setattr(models.native.DeepseekV4MoE, '__init__', fail)
    with pytest.raises(RuntimeError, match='allocation failed'):
        models.HcuV41EplbMoE(cfg, prefix='model.layers.0.ffn')
    assert models._MOE_CONFIG.get() is None
    with pytest.raises(RuntimeError, match='outside owned construction'):
        models._eplb_factory()


def test_factory_adds_capacity_without_replacing_native_globals(chain, monkeypatch):
    cfg = static_config(chain.cfg)
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    calls = []
    original = models._BASE_MOE_NATIVE.__globals__['FusedMoEFactory']
    monkeypatch.setattr(models.native_v4, 'FusedMoEFactory',
                        lambda **kwargs: calls.append(kwargs))
    token = models._MOE_CONFIG.set(cfg)
    try:
        models._eplb_factory(num_experts=384, prefix='model.layers.0.ffn.experts')
    finally:
        models._MOE_CONFIG.reset(token)
    assert calls == [{'num_experts': 384, 'prefix': 'model.layers.0.ffn.experts',
                      'enable_eplb': True, 'num_redundant_experts': 32}]
    assert models._EPLB_BASE_MOE_INIT.__globals__['FusedMoEFactory'] is models._eplb_factory
    assert models.HcuV41EplbMoE.__mro__[1:3] == (
        models.native.DeepseekV4MoE, models._HcuEplbBaseMoE)
    # The only global substitution here is pytest's final factory double.
    # The production constructor retains its original private namespace.
    assert original is not models._eplb_factory


@pytest.mark.parametrize('recording,physical,local', [(False, 416, 52), (True, 384, 48)])
def test_model_protocol_publishes_ep_physical_counts(chain, recording, physical, local):
    cfg = static_config(chain.cfg, recording=recording)
    routed = NS(local_num_experts=local, moe_config=NS(
        num_experts=physical, moe_parallel_config=NS(ep_size=8)))
    moe = NS(n_logical_experts=384, prefix='model.layers.0.ffn',
             experts=NS(routed_experts=routed, eplb_state=object()))
    runtime.publish_physical_metadata(moe, cfg, moe.prefix)
    assert moe.n_physical_experts == physical
    assert moe.n_local_physical_experts == local
    assert moe.n_redundant_experts == physical - 384
    routed.moe_config.num_experts += 8
    with pytest.raises(runtime.StaticEplbError, match='layout mismatch'):
        runtime.publish_physical_metadata(moe, cfg, moe.prefix)
