"""Exercise Core's shared workspace lock with dynamic DeepEP routing."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.v1.worker import workspace

from hcu_vllm_das.moe import dsv4_slimquant as candidate


@pytest.mark.parametrize('topk', [1, 6])
def test_profile_reserves_ht_even_if_only_ll_runs_before_lock(monkeypatch, topk):
    device = torch.device('meta')
    manager = workspace.WorkspaceManager(device)
    monkeypatch.setattr(workspace, '_manager', manager)
    monkeypatch.setattr(torch.accelerator, 'empty_cache', lambda: None)
    monkeypatch.setattr(mk, 'current_platform', SimpleNamespace(is_cpu=lambda: False))
    moe = SimpleNamespace(max_num_tokens=8192, moe_parallel_config=SimpleNamespace(dp_size=8),
                          experts_per_token=topk, num_local_experts=32, hidden_dim=4096,
                          intermediate_size_per_partition=2048, in_dtype=torch.bfloat16)
    experts = object.__new__(candidate.HcuCTContiguousExperts)
    masked = object.__new__(candidate.HcuCTMaskedExperts)
    masked.max_num_tokens, masked.num_dispatchers = 384, 8
    prepare = SimpleNamespace(allocate_fused_expert_output=lambda *args: None)

    def allocate(delegate, tokens, counts=None):
        kernel = SimpleNamespace(fused_experts=delegate, prepare_finalize=prepare)
        metadata = None if counts is None else mk.ExpertTokensMetadata(None, torch.tensor(counts))
        return mk.FusedMoEKernelModularImpl._allocate_buffers(
            kernel, moe.in_dtype, device, tokens, tokens, 4096, 4096, topk, 256, 32,
            metadata, None,
        )

    layer = SimpleNamespace(w13_weight=None, w2_weight=None, w13_weight_scale=None,
                            w2_weight_scale=None, activation=None, expert_map=None,
                            global_num_experts=256, apply_router_weight_on_input=False)
    method = object.__new__(candidate.HcuDSV4SlimQuantMoEMethod)
    method._pro_tp16 = False
    method.moe, method._backend, method._failed = moe, 'deepep_auto', False
    method._weights = SimpleNamespace(state='ready', bundle=SimpleNamespace(validate=lambda *args: None))
    method.moe_kernel = SimpleNamespace(apply=lambda **kwargs: allocate(masked, 384 * 8))
    method.apply(layer, torch.empty(1, 4096, device=device), None, None, None, None)
    manager.lock()
    allocate(masked, 384 * 8)
    allocate(experts, 8192, [256 * topk] * 32)
    for routes in (1, min(2, topk), topk):
        counts = [2048 * routes] * 32
        allocate(experts, 65536, counts)
        counts[0] -= 31
        counts[1:] = [count + 1 for count in counts[1:]]
        allocate(experts, 65536, counts)
    with pytest.raises(AssertionError, match='Workspace is locked'):
        allocate(experts, 65536, [65536] * 32)
