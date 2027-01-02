# SPDX-License-Identifier: Apache-2.0
"""Check packed SiTU via Core routing with synthetic INT4 weights. No checkpoint needed."""
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.hcu

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 512, 1024, 32, 4


def _load(layer):
    # The archived scale multiplies the high four bits, not an integer in [-8, 7].
    rng = torch.Generator().manual_seed(3928)
    ref = {}
    for expert in range(EXPERTS):
        for shard in ("w1", "w3", "w2"):
            dst = "w2" if shard == "w2" else "w13"
            rows, cols = (HIDDEN, INTERMEDIATE) if shard == "w2" else (INTERMEDIATE, HIDDEN)
            signed = torch.randint(-8, 8, (rows, cols), dtype=torch.int8, generator=rng)
            packed = (signed[:, ::2] << 4) | (signed[:, 1::2] & 15)
            scale = .5 + torch.rand((rows, 1), generator=rng, dtype=torch.float32)
            scale *= .0005 if shard == "w2" else .002
            ref[expert, shard] = signed.float() * (16 * scale)
            for suffix, value in (("_scale", scale), ("", packed)):
                name = dst + "_weight" + suffix
                param = getattr(layer, name)
                param.weight_loader(param, value, name, shard, expert)
    layer.quant_method.process_weights_after_loading(layer)
    # Preparation must not rescale the matrices if Core finalizes them twice.
    layer.quant_method.process_weights_after_loading(layer)
    return ref


def _dequant(x):
    scale = x.float().abs().amax(1, keepdim=True).clamp_min(1.e-9) / 127
    return (x.float() / scale).round().clamp(-127, 127) * scale


def _reference(x, logits, ref, parts, linear):
    from vllm.model_executor.layers.activation import SituAndMul
    # Derive the selected experts independently from the original router logits.
    vals, ids = torch.topk(logits, TOP_K)
    weights = vals.softmax(-1)
    result = torch.zeros_like(x, dtype=torch.float32)
    params = SimpleNamespace(beta=4., linear_beta=linear)
    for expert in range(EXPERTS):
        rows, slots = torch.where(ids == expert)
        if not len(rows):
            continue
        q = _dequant(x[rows])
        gate = q @ ref[expert, "w1"].T
        up = q @ ref[expert, "w3"].T
        act = SituAndMul.forward_native(params, torch.cat((gate, up), dim=1).bfloat16())
        # The second GEMM uses an independent activation scale on each TP rank.
        act = torch.cat([_dequant(piece) for piece in act.chunk(parts, dim=1)], dim=1)
        result[rows] += (act @ ref[expert, "w2"].T) * weights[rows, slots, None]
    return result


def _run_case(cfg, rank, size, device, ep, linear):
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from hcu_vllm_das.moe.slimquant_situ import PackedSituExperts

    cfg.parallel_config.enable_expert_parallel = ep
    with torch.device(device):
        runner = FusedMoEFactory(
            num_experts=EXPERTS, top_k=TOP_K, hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE, params_dtype=torch.bfloat16,
            activation="situ", activation_situ_beta=4., activation_situ_linear_beta=linear,
            prefix=f"model.layers.{int(linear is None)}.mlp.experts", quant_config=cfg.quant_config,
        )
    layer = runner.routed_experts
    assert isinstance(layer.quant_method, PackedSituExperts), type(layer.quant_method)
    assert layer.moe_config.moe_parallel_config.use_ep == ep
    assert layer.moe_config.num_local_experts == (EXPERTS // size if ep else EXPERTS)
    ref = _load(layer)
    for n in (1, 33):
        x = torch.empty(n, HIDDEN, dtype=torch.bfloat16, device=device)
        logits = torch.empty(n, EXPERTS, device=device, dtype=torch.float32)

        def change(t):
            rng = torch.Generator().manual_seed(t + 41)
            host = torch.randn(n, HIDDEN, dtype=torch.float32, generator=rng).bfloat16()
            offsets = torch.arange(n).unsqueeze(-1) + t * (EXPERTS // 2 + 1)
            scores = ((torch.arange(EXPERTS) + offsets) % EXPERTS).float() / TOP_K
            x.copy_(host)
            logits.copy_(scores)
            return _reference(host, scores, ref, 1 if ep else size, linear)

        with set_forward_context(None, cfg, num_tokens=n):
            change(0)
            with graph_capture(device) as capture:
                for _ in range(2):
                    runner(x, logits)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture.stream):
                    output = runner(x, logits)
            torch.cuda.synchronize()
            for t in (1, 2):
                expected = change(t)
                eager = runner(x, logits).clone()
                graph.replay()
                actual = output.float().cpu()
                err = ((actual - expected).norm() / expected.norm()).item()
                cos = torch.nn.functional.cosine_similarity(
                    actual.flatten(), expected.flatten(), dim=0,
                ).item()
                torch.testing.assert_close(eager, output, rtol=0, atol=0)
                assert torch.isfinite(actual).all() and err < .04 and cos > .999, (
                    rank, size, ep, n, t, err, cos,
                )


def test_situ_packed_routing_and_graph(tmp_path):
    """Also runnable via single-node torchrun for real TP and TP+EP reductions."""
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from hcu_adapter.bridges.vllm_model_load import POST_MODEL_LOAD_WORKER
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import cleanup_dist_env_and_memory, parallel_state as ps
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker import workspace

    size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    assert int(os.environ.get("LOCAL_WORLD_SIZE", "1")) == size
    assert int(os.environ.get("RANK", "0")) == rank
    assert EXPERTS % size == 0 and EXPERTS // size >= TOP_K
    device = torch.device("cuda", rank)
    assert not torch.distributed.is_initialized(), "requires an independent process group"
    with torch.cuda.device(device), torch.no_grad():
        pc = ParallelConfig(tensor_parallel_size=size,
                            distributed_executor_backend="mp" if size > 1 else "uni")
        cfg = VllmConfig(parallel_config=pc)
        assert pc.worker_cls == POST_MODEL_LOAD_WORKER
        cfg.quant_config = SlimQuantConfig(dict(quant_method="slimquant_w4a8", activation_scheme="dynamic"))
        own_workspace = not workspace.is_workspace_manager_initialized()
        # Mirror Worker initialization. A bare process group ignores Core's
        # platform choice and can enable an unsupported custom all-reduce.
        previous = ps._ENABLE_CUSTOM_ALL_REDUCE
        ps.set_custom_all_reduce(not pc.disable_custom_all_reduce)
        try:
            with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16):
                ps.init_distributed_environment(
                    world_size=size, rank=rank, local_rank=rank, backend="nccl",
                    distributed_init_method="env://" if size > 1 else f"file://{tmp_path / 'store'}",
                )
                ps.initialize_model_parallel(size, 1)
                if own_workspace:
                    workspace.init_workspace_manager(device)
                _run_case(cfg, rank, size, device, ep=False, linear=2.5)
                _run_case(cfg, rank, size, device, ep=size > 1, linear=None)
        finally:
            ps.set_custom_all_reduce(previous)
            if own_workspace:
                workspace.reset_workspace_manager()
            cleanup_dist_env_and_memory()
