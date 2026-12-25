# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the HY4 Flash producer on unmodified Core 0.33."""

from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode as Mode
from vllm.v1.worker.gpu import model_runner as core
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.utils import AttentionGroup

from hcu_vllm_das.hy4_constructor import bind_constructor
from hcu_vllm_das.models.hy_v4_flash import pcp_global_write as write
from hcu_vllm_das.models.hy_v4_flash import pcp_runner as runner
from hcu_vllm_das.models.hy_v4_flash import pcp_runtime as runtime
from test_hyv4_flash_pcp_runtime import configuration


pytestmark = pytest.mark.skipif(
    runtime.native_global_write(), reason="requires stock vLLM without PCP backport"
)


def producer():
    p = write.FlashPCPManager(
        8, 0, torch.device("cpu"), True, max_num_reqs=16, max_num_tokens=128
    )
    p.init_cache_write([[NS(pcp_write_group=object())]])
    return p


def batch(n, tokens):
    return InputBatch.make_dummy(n, tokens, InputBuffers(16, 128, torch.device("cpu")))


def test_stock_abi_and_scoped_factories():
    runtime.require_core_contract()
    init = core.GPUModelRunner.initialize_kv_cache
    private = bind_constructor(
        init,
        {
            "init_attn_backend": runner._init_attn,
            "ModelCudaGraphManager": partial(runner.FlashPCPGraphManager, producer()),
        },
    )
    assert private.__globals__ is not init.__globals__
    assert private.__globals__["init_attn_backend"] is runner._init_attn
    assert init.__globals__["init_attn_backend"] is core.init_attn_backend
    assert runner._init_attn.__globals__["AttentionGroup"] is runner.FlashPCPAttentionGroup
    assert core.init_attn_backend.__globals__["AttentionGroup"] is AttentionGroup
    assert core.GPUModelRunner.pcp_manager_cls.fget(None) is write.PCPManager
    assert "pcp_write_group" not in AttentionGroup.__dataclass_fields__
    assert not hasattr(write.PCPManager, "init_cache_write")


def test_dispatch_admission_does_not_capture_decoder(monkeypatch):
    config = configuration(1, 8)
    monkeypatch.setenv("HCU_HY4_FLASH_EXPERIMENTAL_PCP", "1")
    monkeypatch.delenv("HCU_HY4_FLASH_EXPERIMENTAL_PCP_EP_HT", raising=False)
    assert runtime.use_plugin_runner(config)
    config.parallel_config.prefill_context_parallel_size = 1
    assert not runtime.use_plugin_runner(config)
    config.parallel_config.prefill_context_parallel_size = 8
    config.model_config.hf_text_config.model_type = "other"
    assert not runtime.use_plugin_runner(config)
    monkeypatch.delenv("HCU_HY4_FLASH_EXPERIMENTAL_PCP")
    assert not runtime.use_plugin_runner(NS())


@pytest.mark.parametrize("size", (1, 15, 16, 17, 37, 512, 8192))
def test_dispatch_matches_each_rank_and_consumes_once(size):
    mgr = producer()
    tokens = np.array([size], dtype=np.int32)
    flags = np.array([True])
    actual = [list(mgr._iter_rank_chunks(i, tokens, flags)) for i in range(8)]
    max_rows = max(map(len, actual))
    max_tok = max(sum(row[2] for row in part) for part in actual)
    assert sum(sum(r[2] for r in part) for part in actual) == size
    assert mgr.get_num_tokens_for_dispatch(tokens, flags) == max_tok
    graph = object.__new__(runner.FlashPCPGraphManager)
    graph._producer = mgr
    graph._graphs_captured = False
    graph._resolve_effective_loras = lambda n: n
    assert graph.dispatch(1, max_tok, None, 0).num_reqs == max_rows
    assert graph.dispatch(1, max_tok, None, 0).num_reqs == 1


def test_group_isolates_capacity_and_preserves_scheduler():
    class FakeBuilder:
        requires_block_table_width = False

        def __init__(self, spec, names, cfg, device):
            self.local = cfg.scheduler_config.max_num_seqs
            self.pcp_write_metadata_builder = runtime.global_request_capacity.get()

    config = NS(scheduler_config=NS(max_num_seqs=16))
    group = runner.FlashPCPAttentionGroup(
        NS(get_builder_cls=lambda: FakeBuilder), ["k"], NS(), 0
    )
    group.create_metadata_builders(config, "cpu")
    assert config.scheduler_config.max_num_seqs == 16
    assert group.metadata_builders[0].local == 32
    assert group.pcp_write_group.metadata_builders == [16]
    assert runtime.global_request_capacity.get() is None
    assert group.pcp_write_group.pcp_write_group is None


def test_mapping_handles_multidimensional_and_noncontiguous_tokens():
    mapping = write.PCPTokenMapping(
        torch.tensor([2, 0, 1, 0]), torch.tensor([True, True, True, False])
    )
    x = torch.arange(12).reshape(3, 4)[:, ::2]
    group = Mock()
    group.all_gather.side_effect = lambda v, dim: v
    with patch.object(write, "get_pcp_group", return_value=group):
        y = write.pcp_causal_gather(x, mapping)
    assert group.all_gather.call_args.args[0].is_contiguous()
    assert y.tolist() == [[8, 10], [0, 2], [4, 6], [0, 0]]
    assert mapping.restore(torch.tensor([1, 2, 3])).tolist() == [3, 1, 2, 0]


def test_reusable_causal_batch_clears_rows_slots_and_positions():
    mgr = producer()
    local = batch(2, 4)
    for n, t in [(8, 29), (1, 3)]:
        parent = batch(n, t)
        parent.positions.copy_(torch.arange(t))
        mgr._hidden_restore_idx = torch.arange(t - 1, -1, -1)
        mgr._stage_write_batch(local, parent)
        result = mgr._write_batch
        assert (result.num_reqs_after_padding, result.num_tokens_after_padding) == (16, 32)
        assert result.query_start_loc_np[-1] == t
        assert torch.all(result.query_start_loc[n:] == t)
        assert not result.positions[t:].any() and not result.seq_lens[n:].any()
        assert not result.seq_lens_cpu_upper_bound[n:].any()
        assert mgr._write_mapping.restore_mask[:32].sum() == t
        assert not mgr._write_mapping.restore_indices[t:32].any()
        if t == 29:
            saved = result.positions.data_ptr()
        else:
            assert result.positions.data_ptr() == saved
    mgr._gathered_kv_slot_mappings = torch.ones((2, 128), dtype=torch.long)
    mgr._global_batch_slot_mappings = torch.ones((2, 128), dtype=torch.long)
    got = mgr.get_dummy_slot_mappings(4)
    assert got.shape == (2, 32)
    assert torch.all(got == write.PAD_SLOT_ID)
    assert torch.all(mgr._global_batch_slot_mappings == write.PAD_SLOT_ID)


def test_capture_uses_persistent_buffers_without_previous_request_indices():
    mgr = producer()
    local = batch(2, 3)
    mgr.prepare_inputs_for_capture_or_profile(local)
    q = mgr._write_batch
    assert (q.num_reqs, q.num_tokens) == (16, 24)
    assert mgr._write_mapping.restore_indices[:24].tolist() == list(range(24))
    assert mgr._write_mapping.restore_mask[:24].all()


@pytest.mark.parametrize("mode,expected", [(Mode.NONE, (2, 5)), (Mode.FULL, (8, 16))])
def test_queries_keep_local_metadata_and_get_dedicated_global_writes(mode, expected):
    mgr = producer()
    mgr._block_tables = NS(input_block_tables=(torch.zeros(16, 4),))
    mgr._global_batch_slot_mappings = torch.zeros((1, 128), dtype=torch.long)
    mgr._hidden_restore_idx = torch.tensor([0, 4, 2, 3, 1])
    mgr._stage_write_batch(batch(1, 2), batch(2, 5))
    queries = {"pool": NS(), "swa": NS()}
    companion = NS()
    groups = [[NS(pcp_write_group=companion), NS(pcp_write_group=None)]]
    writes = NS()
    with patch(
        "vllm.v1.worker.gpu.attn_utils.build_attn_metadata",
        return_value={"pool": writes},
    ) as make:
        got = mgr.attach_writes(queries, mode, groups, NS(), True)
    params = make.call_args.kwargs
    assert (params["num_reqs"], params["num_tokens"]) == expected
    assert params["attn_groups"] == [[companion]]
    assert params["for_cudagraph_capture"] is True
    assert got is queries and got["pool"].write_metadata is writes
    assert got["pool"].pcp.restore_mask.sum() == 5
    assert not hasattr(got["swa"], "pcp")


def test_planner_accepts_plugin_indexpool_source():
    import ast
    import hashlib
    import inspect

    from hcu_vllm_das.models.hy_v4_flash import hisparse_planner_compat as planner
    from hcu_vllm_das.models.hy_v4_flash import indexpool_cache

    tree = ast.parse(inspect.getsource(indexpool_cache))
    digest = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    assert planner._ABI[indexpool_cache.__name__] == digest


def test_worker_checks_single_installation(monkeypatch, capsys):
    import json
    import os
    from pathlib import Path

    monkeypatch.setenv("HCU_HY4_FLASH_REQUIRE_STOCK_CORE", "1")
    runtime.check_stock_worker()
    line = next(
        s for s in capsys.readouterr().out.splitlines()
        if s.startswith("HY4_FLASH_SOURCES ")
    )
    proof = json.loads(line.split(" ", 1)[1])
    assert proof["pid"] == os.getpid()
    paths = proof["origins"]
    location = Path(paths["vllm"]).parent
    assert Path(paths["vllm.v1.worker.gpu.model_runner"]) == (
        location / "v1/worker/gpu/model_runner.py"
    )
    assert Path(paths[runtime.__name__]).is_relative_to(Path(paths["hcu_vllm_das"]).parent)
    monkeypatch.setattr(runtime, "native_global_write", lambda: True)
    with pytest.raises(RuntimeError, match="Expected stock vLLM"):
        runtime.check_stock_worker()
