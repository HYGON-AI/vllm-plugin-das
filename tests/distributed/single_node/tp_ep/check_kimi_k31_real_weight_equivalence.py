# SPDX-License-Identifier: Apache-2.0
"""TP4 operator equivalence using selected real K3.1 checkpoint weights.

Run with torchrun --standalone --nproc-per-node=4 and --model /checkpoint
--output /artifact/directory. No model server, dummy KV or token sampling.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm_hcu.ops.rms_norm import HcuRMSNorm
    from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear
    from vllm_hcu.model_executor.layers.quantization.kimi_k3_situ import SituAndMul
    from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant as fusion
    from vllm_hcu.patch.worker.op_opt import _kimi_k3_sp_shared_quant as transport
    from lightop.quant import per_token_quant_int8
    config = json.loads((args.model / 'config.json').read_text())['text_config']
    mapping = json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map']

    def load(name, index=None):
        with safe_open(args.model / mapping[name], framework='pt') as reader:
            value = reader.get_tensor(name) if index is None else reader.get_slice(name)[index]
            return value.contiguous().cuda()

    def norm_from(name, width):
        with set_current_vllm_config(VllmConfig()):
            norm = HcuRMSNorm(width, eps=config.get('rms_norm_eps', 1e-6),
                              dtype=torch.bfloat16).cuda().eval()
        norm.weight.data.copy_(load(name))
        norm._forward_method = norm.forward_hip
        return norm

    class Linear:
        def __init__(self, weight, scale):
            self.weight, self.scale = weight, scale
            self.input_size_per_partition = weight.shape[1]
            self.quant_method = NS(supports_quanted_inputs=lambda: True)

        def _forward_with_hcu_quanted(self, x, pair):
            return apply_int8_linear(x, self.weight, self.scale, torch.bfloat16,
                                     x_and_scale_quanted=pair), None

        def __call__(self, x):
            return self._forward_with_hcu_quanted(x, None)

    def gather(x, size):
        assert size == world
        out = x.new_empty((x.shape[0] * world, *x.shape[1:]))
        dist.all_gather_into_tensor(out, x)
        return out

    def scatter(x):
        out = x.new_empty((x.shape[0] // world, *x.shape[1:]))
        dist.reduce_scatter_tensor(out, x.contiguous())
        return out

    results = []
    with torch.inference_mode():
        for layer_id in (1, 47, 92):
            prefix = f'language_model.model.layers.{layer_id}.'
            shared_prefix = prefix + 'block_sparse_moe.shared_experts.'
            intermediate = config['moe_intermediate_size'] * config['num_shared_experts'] // world
            shard = slice(rank * intermediate, (rank + 1) * intermediate)
            gate = load(shared_prefix + 'gate_proj.weight', (shard, slice(None)))
            up = load(shared_prefix + 'up_proj.weight', (shard, slice(None)))
            gate_s = load(shared_prefix + 'gate_proj.weight_scale', (shard, slice(None)))
            up_s = load(shared_prefix + 'up_proj.weight_scale', (shard, slice(None)))
            layer = NS(gate_up_proj=Linear(torch.cat((gate, up)), torch.cat((gate_s, up_s))),
                down_proj=Linear(load(shared_prefix + 'down_proj.weight', (slice(None), shard)),
                                 load(shared_prefix + 'down_proj.weight_scale')),
                act_fn=SituAndMul(config['activation_situ_beta'], config['activation_situ_linear_beta']))
            norm = norm_from(prefix + 'post_attention_layernorm.weight', 7168)
            for rows, amplitude in ((1, 1e-4), (5, 1.), (32, 20.)):
                torch.manual_seed(51 + rank + rows)
                x = torch.randn(rows, 7168, device='cuda', dtype=torch.bfloat16) * amplitude
                if rank == world - 1:
                    x[-1].zero_()
                def reference():
                    full = gather(norm(x), world)
                    partial = layer.down_proj(layer.act_fn(layer.gate_up_proj(full)[0]))[0]
                    return scatter(partial)
                def optimized():
                    y, pair = fusion.try_rms(norm, x)
                    with fusion.source_scope(y, pair):
                        partial = transport.try_shared_mlp(layer, y, world, gather)
                    assert partial is not None
                    return scatter(partial)
                for _ in range(2):
                    expected, actual = reference(), optimized()
                assert torch.equal(actual, expected), (layer_id, rows, 'eager')
                dist.barrier()
                with torch.cuda.graph(old_graph := torch.cuda.CUDAGraph()):
                    expected = reference()
                with torch.cuda.graph(new_graph := torch.cuda.CUDAGraph()):
                    actual = optimized()
                x.mul_(.7); x[:, 0].add_(.125)
                old_graph.replay(); new_graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(actual, expected), (layer_id, rows, 'graph')
                assert torch.isfinite(actual).all()
                results.append({'kind': 'shared_mlp', 'layer': layer_id, 'local_rows': rows,
                    'local_intermediate': intermediate, 'amplitude': amplitude,
                    'eager_bit_exact': True, 'changed_input_graph_bit_exact': True,
                    'max_abs': (actual.float() - expected.float()).abs().max().item()})
                del old_graph, new_graph
                dist.barrier()
            del layer, norm, gate, up, gate_s, up_s

        for layer_id in (3, 47, 92):
            prefix = f'language_model.model.layers.{layer_id}.self_attn.'
            norm = norm_from(prefix + 'q_a_layernorm.weight', 1536)
            shard = slice(rank * 4608, (rank + 1) * 4608)
            linear = Linear(load(prefix + 'q_b_proj.weight', (shard, slice(None))),
                            load(prefix + 'q_b_proj.weight_scale', (shard, slice(None))))
            for rows, amplitude in ((1, 1e-4), (20, 1.), (128, 20.)):
                torch.manual_seed(71 + rank + rows)
                x = torch.randn(rows, 2112, device='cuda', dtype=torch.bfloat16)[:, :1536] * amplitude
                # Preserve the deployed row stride, rather than multiplying a view into a copy.
                storage = torch.empty(rows, 2112, device='cuda', dtype=torch.bfloat16)
                storage[:, :1536].copy_(x)
                x = storage[:, :1536]
                def reference_q():
                    y = norm(x)
                    return y, linear(y)[0]
                def optimized_q():
                    y, pair = fusion.try_rms(norm, x)
                    return y, linear._forward_with_hcu_quanted(y, pair)[0]
                for _ in range(2):
                    expected, actual = reference_q(), optimized_q()
                assert all(torch.equal(a, b) for a, b in zip(actual, expected))
                with torch.cuda.graph(old_graph := torch.cuda.CUDAGraph()):
                    expected = reference_q()
                with torch.cuda.graph(new_graph := torch.cuda.CUDAGraph()):
                    actual = optimized_q()
                storage.add_(.125)
                old_graph.replay(); new_graph.replay()
                torch.cuda.synchronize()
                assert all(torch.equal(a, b) for a, b in zip(actual, expected))
                y, pair = fusion.try_rms(norm, x)
                q, scale = per_token_quant_int8(norm(x))
                assert torch.equal(pair[0], q)
                torch.testing.assert_close(pair[1], scale, rtol=1e-6, atol=0)
                results.append({'kind': 'dsa_qb', 'layer': layer_id, 'rows': rows,
                    'amplitude': amplitude, 'eager_bit_exact': True,
                    'changed_input_graph_bit_exact': True,
                    'indexer_bf16_bit_exact': torch.equal(actual[0], expected[0]),
                    'max_abs': (actual[1].float() - expected[1].float()).abs().max().item()})
                del old_graph, new_graph
            del norm, linear
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'real_weights_rank{rank}.json').write_text(json.dumps(results, indent=2) + '\n')
    dist.barrier()
    if rank == 0:
        print('PASS real checkpoint: 3 shared layers + 3 DSA layers, 3 shapes each, all TP4 ranks; eager and changed-input Graph bit exact', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
