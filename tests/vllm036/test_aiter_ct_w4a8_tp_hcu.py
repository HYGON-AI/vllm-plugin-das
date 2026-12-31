# SPDX-License-Identifier: Apache-2.0
"""Local TP/EP rank checks and an optional torchrun EP8 collective test."""

import inspect
import json
import os
import subprocess
import sys
from datetime import timedelta
from typing import NamedTuple

import pytest

pytestmark = pytest.mark.hcu
TAG = "HCU_CT_TP_W4A8="


class _Case(NamedTuple):
    experts: int = 256
    hidden: int = 6144
    intermediate: int = 256
    topk: int = 8
    tp: int = 8
    rank: int = 1
    ep: bool = False
    prefill: bool = False


EP8 = _Case(512, 4096, 1280, ep=True)


@pytest.mark.parametrize("tp", [2, 4, 8, "ep8", "ep8-prefill"])
def test_stacked_w4a8_rank1_aiter_and_changed_graph(tp):
    if os.environ.get("HCU_VLLM036_AITER_INT8_LIVE") != "1":
        pytest.skip("requires the installed HCU AITER runtime")
    result = subprocess.run([sys.executable, "-P", "-B", __file__, str(tp)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert result.returncode == 0, result.stdout
    rows = [json.loads(line[len(TAG):]) for line in result.stdout.splitlines() if line.startswith(TAG)]
    assert len(rows) == 1 and len(rows[0]["replays"]) == 2, result.stdout
    ep = tp in ("ep8", "ep8-prefill")
    assert rows[0]["tp"] == (8 if ep else tp) and rows[0]["ep"] == ep and rows[0]["rank"] == 1
    assert rows[0]["prefill"] == ([1025, 16384] if tp == "ep8-prefill" else [])


def _layer(case):
    import torch
    from hcu_vllm_das.quantization.channel_w4a8 import ChannelW4A8Config
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, MoEActivation, RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization import get_quantization_config

    E, H, I, TOPK, TP, RANK, EP, PREFILL = case
    prefix = "model.layers.0.mlp.experts" if TP == 8 else "language_model.layers.1.moe.experts"
    packed = dict(
        targets=[f"{prefix}.{proj}" for proj in (
            "gate_up_proj", "down_proj", "1.gate_proj", "1.up_proj", "1.down_proj")],
        format="pack-quantized",
        weights=dict(type="int", num_bits=4, strategy="channel", symmetric=True),
        input_activations=dict(type="int", num_bits=8, strategy="token", symmetric=True, dynamic=True),
    )
    config = dict(quant_method="compressed-tensors", format="pack-quantized",
                  config_groups={"packed": packed}, ignore=[])
    if TP == 2:
        # The checkpoint-level format applies to all projections in this group.
        packed.pop("format")
    name = ChannelW4A8Config.override_quantization_method(config, None)
    assert name == "hcu_channel_w4a8" and get_quantization_config(name) is ChannelW4A8Config
    quant = ChannelW4A8Config.from_config(config)
    quant.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    parallel = FusedMoEParallelConfig.make_no_parallel()
    if EP:
        parallel.use_ep = True
        parallel.ep_size, parallel.ep_rank = TP, RANK
    else:
        parallel.tp_size, parallel.tp_rank = TP, RANK
    limit = 10.0 if EP and not PREFILL else None
    moe = FusedMoEConfig(
        num_experts=E, num_local_experts=E // TP if EP else E, num_logical_experts=E, experts_per_token=TOPK,
        hidden_dim=H, intermediate_size=I if EP else I * TP, device="cuda",
        activation=MoEActivation.SWIGLUSTEP if limit else MoEActivation.SILU,
        **({'max_num_tokens': 16384} if PREFILL else {}),
        swiglu_limit=limit,
        routing_method=RoutingMethodType.Default, moe_parallel_config=parallel,
        in_dtype=torch.bfloat16, moe_backend="aiter",
    )
    with torch.device("cuda"):
        maps = ExpertMapManager(H, TOPK, E, 0, None, parallel, "linear", False)
        layer = RoutedExperts(prefix, torch.bfloat16, moe, quant, maps, swiglu_limit=limit)
    assert parallel.use_ep == EP and moe.intermediate_size_per_partition == I
    assert type(layer.quant_method).__name__ == "CTTPAiterW4A8Method"
    return layer


def _load(layer, case):
    import torch

    # Uniform random INT32 words are eight offset-binary INT4 codes each.
    # Keep an independent rank-local oracle, materializing just one full projection
    # at a time. XOR a different nibble into every other rank's codes.
    E, H, I, _, TP, RANK, EP, _ = case
    local = E // TP if EP else E

    def words(rows, cols):
        return torch.randint(-(1 << 31), 1 << 31, (local, rows, cols // 8),
                             dtype=torch.int32, device="cuda")

    def scale(rows):
        return (torch.rand((local, rows, 1), device="cuda") * .003 + .004).bfloat16()

    gate, down = words(2 * I, H), words(H, I)
    s13, s2 = scale(2 * I), scale(H)
    ranks = torch.arange(TP, device="cuda", dtype=torch.int32) - RANK
    mask = ranks * 0x11111111
    factors = (1 + ranks.bfloat16() / 2)[:, None, None]

    def checkpoint():
        for row in range(local):
            expert = row + (RANK * local if EP else 0)
            for proj, data, scales in (
                ("gate_proj", gate[row, :I], s13[row, :I]),
                ("up_proj", gate[row, I:], s13[row, I:]),
                ("down_proj", down[row], s2[row]),
            ):
                prefix = f"{expert}.{proj}.weight"
                if EP:
                    packed = data
                    shape = (data.shape[0], data.shape[1] * 8)
                elif proj == "down_proj":
                    packed = (data[:, None, :] ^ mask[None, :, None]).reshape(H, -1)
                    shape = (H, I * TP)
                else:
                    packed = (data[None, :, :] ^ mask[:, None, None]).reshape(I * TP, -1)
                    scales = (scales * factors).reshape(-1, 1)
                    shape = (I * TP, H)
                yield prefix + "_packed", packed
                yield prefix + "_scale", scales
                yield prefix + "_shape", torch.tensor(shape, dtype=torch.int32)

    assert len(list(layer.load_weights(checkpoint()))) == 9 * local
    for key, data in (("w13", gate), ("w2", down)):
        assert torch.equal(getattr(layer, key + "_weight_packed"), data)
    return gate.view(torch.uint8), down.view(torch.uint8), s13.float(), s2.float()


def _error(actual, expected, *, route_fraction=1.0):
    delta = (actual - expected).square().mean().sqrt().item()
    rms = expected.square().mean().sqrt().item()
    assert 0 < route_fraction <= 1
    assert rms >= .001 * route_fraction and delta <= .03 * rms, (delta, rms, route_fraction)
    return dict(rms=rms, nrmse=delta / rms)


def _component(case, *, distributed=False):
    import torch
    torch.set_num_threads(1)
    import torch.distributed as dist
    E, H, _, TOPK, TP, RANK, EP, PREFILL = case
    device = RANK if distributed else 0
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    from hcu_adapter.bridges.vllm_capabilities import AITER_MOE_ARCHES
    assert arch in AITER_MOE_ARCHES
    budget = int(os.environ.get("HCU_INT8_TEST_ALLOCATOR_MIB", "6144"))
    torch.cuda.set_per_process_memory_fraction(budget * 1024**2 / props.total_memory)
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    hcu_runtime_plugin()
    import aiter.moe as vendor
    from hcu_vllm_das.models.hy_v4_flash.w4a8 import routed_reference
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import KernelConfig
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda", device))
    functions = ("get_aiter_moe_config", "aiter_moe_shfl_weight", "aiter_moe")
    codes = {inspect.unwrap(getattr(vendor, name)).__code__: name for name in functions}
    counts = dict.fromkeys(functions, 0)
    scales = []
    solutions = set()

    def observe(frame, event, result):
        key = codes.get(frame.f_code)
        if key == "aiter_moe" and event == "call" and not scales:
            scales.extend((frame.f_locals["w1_scale"], frame.f_locals["w2_scale"]))
        if event != "return" or not key or result is None:
            return
        if key == "get_aiter_moe_config":
            ok, plan = result
            if not ok or plan.quant_type != vendor.MoeQuantType.W4A8:
                return
            assert frame.f_locals.get("spec_sol_type") is None
            assert plan.solution_type in (vendor.MoeSolutionType.MOE_C, vendor.MoeSolutionType.TRITON)
            assert plan.need_shuffle == (plan.solution_type == vendor.MoeSolutionType.MOE_C)
            solutions.add(plan.solution_type)
        if key == "aiter_moe":
            plan = frame.f_locals["moe_config"]
            assert plan.quant_type == vendor.MoeQuantType.W4A8
            assert plan.solution_type in solutions
            assert frame.f_locals["use_weight_shuffle"] == plan.need_shuffle
        counts[key] += 1

    config = VllmConfig(kernel_config=KernelConfig(moe_backend="aiter"))
    with set_current_vllm_config(config), torch.inference_mode():
        torch.manual_seed(822)
        x = torch.empty((16, H), dtype=torch.bfloat16, device="cuda")
        weights = torch.empty((16, TOPK), dtype=torch.float32, device="cuda")
        ids = torch.empty_like(weights, dtype=torch.int32)

        def change(offset):
            x.normal_(0, .1)
            weights.copy_(torch.softmax(torch.randn_like(weights), -1))
            if distributed:
                # Shift both the owner and the local slot across the batch.
                rows = torch.arange(ids.numel(), device="cuda").view_as(ids)
                ids.copy_((rows * (E // TP + 1) + offset) % E)
                for tensor in (x, weights, ids):
                    dist.broadcast(tensor, src=0)
            elif EP:
                # Mix local, remote and exclusively remote tokens on rank one.
                ids.copy_((torch.arange(ids.numel(), device="cuda").view_as(ids)
                           + offset + E // TP - 4) % (E // TP * 3))
            else:
                ids.copy_((torch.arange(ids.numel(), device="cuda").view_as(ids) + offset) % E)

        def forward():
            return layer.forward_modular(x, weights, ids)

        change(0)
        sys.setprofile(observe)
        try:
            layer = _layer(case)
            torch.manual_seed(822 + RANK if distributed else 822)
            raw = _load(layer, case)
            layer.quant_method.process_weights_after_loading(layer)
            forward()
        finally:
            sys.setprofile(None)
        assert counts["get_aiter_moe_config"] and counts["aiter_moe"] and len(solutions) == 1, counts
        solution, = solutions
        shuffled = solution == vendor.MoeSolutionType.MOE_C
        assert counts["aiter_moe_shfl_weight"] == int(shuffled)
        for actual, original in zip(scales, raw[2:], strict=True):
            assert torch.equal(actual.reshape_as(original), original / 16 if shuffled else original)
        forward()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        before = counts["aiter_moe"]
        sys.setprofile(observe)
        try:
            with torch.cuda.graph(graph):
                output = forward()
        finally:
            sys.setprofile(None)
        assert counts["aiter_moe"] == before + 1, counts
        replays = []
        for offset in (1, 17 if EP else 128):
            change(offset)
            local_ids = ids
            if EP:
                local_ids = ids - RANK * (E // TP)
                local_ids = torch.where((local_ids >= 0) & (local_ids < E // TP), local_ids, -1)
            expected = routed_reference(x, weights, local_ids, *raw, swiglu_limit=layer.swiglu_limit)
            eager = forward().clone()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, eager, atol=0, rtol=0)
            assert output.shape == expected.shape and output.dtype == expected.dtype
            assert torch.isfinite(output).all() and torch.isfinite(expected).all()
            actual, expected = output.float(), expected.float()
            if distributed:
                # The synthetic experts have independent, centered weights.
                # Their output variances add with squared router coefficients.
                # Scale only the signal floor by this shard's share of the L2
                # norm, independent of the measured output or reference error.
                owned = weights.masked_fill(local_ids < 0, 0)
                fraction = (owned.norm() / weights.norm()).item()
                local = _error(actual, expected, route_fraction=fraction)
                # This harness owns the reduction only because forward_modular
                # is a local expert call. A serving engine uses Core's reducer.
                dist.all_reduce(actual)
                dist.all_reduce(expected)
            metrics = _error(actual, expected)
            if distributed:
                metrics["local"] = dict(**local, route_fraction=fraction)
            replays.append(metrics)
        prefill = []
        if PREFILL:
            # Same rank and independently decoded CT weights as the graph oracle.
            # Exercise a partial last block and the full scheduler budget.
            for rows in (1025, 16384):
                index = torch.arange(rows, device="cuda") % x.shape[0]
                actual = layer.forward_modular(x[index], weights[index], ids[index])
                target = expected[index].float()
                error = (actual.float() - target).norm() / target.norm()
                assert error.item() <= .03, (rows, error)
                prefill.append(rows)
    return dict(arch=arch, ep=EP, distributed=distributed, tp=TP, rank=RANK, solution=solution,
                calls=counts, replays=replays, prefill=prefill)


def _distributed_ep8():
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["LOCAL_WORLD_SIZE"]) == EP8.tp == torch.cuda.device_count()
    assert int(os.environ["WORLD_SIZE"]) == EP8.tp and int(os.environ["RANK"]) == rank
    assert 0 <= rank < EP8.tp
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        assert dist.get_world_size() == EP8.tp and dist.get_rank() == rank
        return _component(EP8._replace(rank=rank), distributed=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("HCU_VLLM036_AITER_INT8_LIVE") != "1":
        raise SystemExit("Set HCU_VLLM036_AITER_INT8_LIVE=1 on an idle HCU")
    cases = {
        "2": _Case(hidden=2048, intermediate=512, tp=2),
        "4": _Case(512, 2560, 320, 10, 4),
        "8": _Case(),
        "ep8": EP8,
        "ep8-prefill": _Case(intermediate=2048, ep=True, prefill=True),
    }
    mode = sys.argv[1] if len(sys.argv) > 1 else "8"
    if len(sys.argv) > 2 or mode not in (*cases, "ep8-dist"):
        raise SystemExit("expected TP width 2, 4, 8, ep8, ep8-prefill or ep8-dist")
    report = _distributed_ep8() if mode == "ep8-dist" else _component(cases[mode])
    print(TAG + json.dumps(report))
