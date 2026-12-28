# SPDX-License-Identifier: Apache-2.0
"""Default installed-CPU coverage for Engram's live compilation boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash"
MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
         "GPU_DEVICE_ORDINAL", "NVIDIA_VISIBLE_DEVICES")
OP = "hcu_hyv4_flash_engram_hashes"


class NativeEngramBoundaryContracts(unittest.TestCase):
    def test_profile_compile_replay_uses_live_owner_and_metadata(self):
        env = dict(os.environ, HCU_ADAPTER_HOST="none", VLLM_PLUGINS="__disabled__",
                   PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        env.update({key: "-1" for key in MASKS})
        env["HCU_ENGRAM_CPU_BOUNDARY_CHILD"] = "1"
        run = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                              "--native-cpu-child"], env=env, capture_output=True,
                             text=True, timeout=180)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        lines = [line for line in run.stdout.splitlines()
                 if line.startswith("ENGRAM_CPU_RESULT=")]
        self.assertEqual(len(lines), 1, run.stdout)
        result = json.loads(lines[0].split("=", 1)[1])
        self.assertEqual(result["graphs"], 1)
        self.assertFalse(result["cuda_initialized"])
        self.assertEqual(result["live_replays"], 3)
        print(lines[0])


def _check_packed_projection(torch, production):
    # Exercise the installed schema and fake kernel in a process with no GPU.
    from unittest.mock import patch

    name = "hcu_hyv4_flash_engram_project_reduce"
    library = torch.library.Library("vllm", "IMPL", "CPU")
    library.impl(name, production._project_reduce)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def project(x, weights, biases):
        return torch.ops.vllm.hcu_hyv4_flash_engram_project_reduce(x, weights, biases)

    def reduce(tensor):
        calls.append(tuple(tensor.shape))
        return tensor + 1

    with (torch.inference_mode(), torch.random.fork_rng(devices=[]),
          patch.object(production, "tensor_model_parallel_all_reduce", reduce)):
        torch.random.default_generator.manual_seed(123)
        weights = [torch.randn(3072, 32, dtype=torch.bfloat16) for _ in range(5)]
        biases = [torch.randn(3072, dtype=torch.bfloat16) for _ in weights]
        compiled = torch.compile(project, backend=backend, fullgraph=True, dynamic=True)
        for rows in (6, 273, 274, 384, 768, 24):
            calls = []
            x = torch.randn(rows, 32, dtype=torch.bfloat16)
            weights[-1] = torch.randn_like(weights[-1])
            biases[0].add_(1)
            actual = compiled(x, weights, biases)
            expected = torch.cat([torch.nn.functional.linear(x, w, b)
                                  for w, b in zip(weights, biases, strict=True)])
            assert actual.is_contiguous() and torch.equal(actual, expected + 1)
            assert calls == ([(5 * rows, 3072)] if rows <= 273 else [(rows, 3072)] * 5)
        assert len(graphs) == 1

    # Keep the CPU implementation registered while exercising real forward.
    _check_tp4_collectives(torch, production)


def _check_tp4_collectives(torch, production):
    from collections import UserDict
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    from vllm.compilation.caching import aot_compile_hash_factors
    from vllm.config import VllmConfig

    from vllm.config.utils import hash_config

    class Config(NS):
        # Keep unrelated Core factors constant while exercising both real hashes.
        compile_factors = VllmConfig.compile_factors

        def __getattr__(self, key):
            return None

    class MappedOptions(UserDict):
        def compile_factors(self):
            return dict(self.items())

    fixed = NS(compile_factors=lambda: dict(test="fixed"))
    options = {"hyv4_flash_engram_cpu_offload": True}

    def make_config():
        return Config(
            model_config=NS(multimodal_config=None, hf_text_config=NS(hidden_size=3072, hc_mult=4),
                            compile_factors=fixed.compile_factors),
            load_config=NS(load_format="auto", compile_factors=fixed.compile_factors),
            aux_output_config=fixed, observability_config=fixed,
            additional_config=options,
        )

    cache = {}

    class Embedding(torch.nn.Module):
        # Keep the production partitioner, avoiding pinned allocations on CPU.
        def __init__(self, sizes, dim, dtype, cpu_offload):
            super().__init__()
            assert cpu_offload is True
            self.tp_size = 4
            self.head_start, self.head_end = production.head_range(
                sizes, self.tp_size, production.get_tensor_model_parallel_rank()
            )
            self.dim = dim

        def forward(self, hashes):
            return torch.ones(hashes.shape[0], self.head_end - self.head_start, self.dim)

    def reduce(tensor):
        calls.append(tuple(tensor.shape))
        return tensor

    group = object()
    props = NS(gcnArchName="gfx936", multi_processor_count=80)

    def vote(value, op, group):
        assert group is tp.cpu_group and op == torch.distributed.ReduceOp.MIN
        assert value.device.type == "cpu" and value.numel() == 1
        votes.append(value.item())
        if not all_eligible:
            value.zero_()

    tp = NS(cpu_group=group)
    hidden = torch.zeros(6, 4, 3072, dtype=torch.bfloat16)
    hashes = torch.zeros(6, 16, dtype=torch.int32)
    with (torch.inference_mode(), torch.random.fork_rng(devices=[]),
          patch.object(production, "FlashEmbedding", Embedding),
          patch.object(production, "_supports_packed_ar", return_value=True) as ar,
          patch.object(production, "tensor_model_parallel_all_reduce", reduce),
          patch.object(torch.cuda, "is_available", return_value=True),
          patch.object(torch.cuda, "current_device", return_value=0),
          patch.object(torch.cuda, "get_device_properties", return_value=props),
          patch("vllm.distributed.get_tp_group", return_value=tp),
          patch.object(torch.distributed, "all_reduce", vote),
          patch.dict(os.environ)):
        for sizes, widths, mode in (
            ([199] * 6 + [149] * 4 + [101] * 6, [288, 288, 384, 576], "uneven"),
            ([149] * 16, [384] * 4, "uniform"),
            ([149] * 16, [384] * 4, "one_off"),
            ([149] * 16, [384] * 4, "uniform"),
            ([149] * 16, [384] * 4, "mixed"),
            ([149] * 16, [384] * 4, "off"),
            ([149] * 16, [384] * 4, "low_capacity"),
            ([149] * 16, [384] * 4, "custom"),
            ([149] * 16, [384] * 4, "mapping"),
        ):
            all_eligible = mode == "uniform"
            expected = [(30, 3072)] if all_eligible else [(6, 3072)] * 5
            os.environ.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
            if mode == "off":
                os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "0"
            layout = NS(layer_ids=[0], primes=[[sizes]], head_dim=96)
            for rank, width in enumerate(widths):
                config = make_config()
                if mode == "custom":
                    config.additional_config = custom = NS(compile_factors=lambda: dict(test="custom"))
                    config.engram_config = NS(cpu_offload=True, compile_factors=fixed.compile_factors)
                if mode == "mapping":
                    config.additional_config = custom = MappedOptions(options)
                if mode == "one_off" and rank == 3:
                    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "0"
                calls, votes = [], []
                ar.return_value = mode != "low_capacity" or rank != 3
                props.gcnArchName = "gfx938" if mode == "mixed" and rank == 3 else "gfx936"
                with patch.object(production, "get_tensor_model_parallel_rank", return_value=rank):
                    model = production.FlashEngram(config, layout, 0, "engram").bfloat16()
                    assert model.stop - model.start == width
                    local = all_eligible or (mode in ("mixed", "low_capacity", "one_off")
                                             and rank != 3)
                    assert votes == [int(local)], (mode, rank, votes)
                    model(hidden, hashes)
                assert len(votes) == 1
                if mode in ("custom", "mapping"):
                    assert config.additional_config is custom
                if mode == "mapping":
                    assert custom == options
                assert calls == expected, (widths, rank, calls)
                # Retain per-rank decisions across new instances, just like
                # guard-free AOT reuse. Ranks 0-2 have identical local settings.
                normal = hash_config(config)
                # Match Core's serialization before hashing. Mega AOT can
                # include nested dictionaries among the Inductor factors.
                aot = str(aot_compile_hash_factors(config))
                for kind, key in (("normal", normal), ("aot", aot)):
                    prior = cache.setdefault((rank, kind, key), calls)
                    assert prior == expected, (kind, mode, rank, prior, expected)
                assert options == {"hyv4_flash_engram_cpu_offload": True}


def _native_cpu_child():
    assert os.environ.get("HCU_ENGRAM_CPU_BOUNDARY_CHILD") == "1"
    assert all(os.environ.get(key) == "-1" for key in MASKS)
    import gc
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    from weakref import ref
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.config import CompilationConfig, CompilationMode
    import hcu_vllm_das.models.hy_v4_flash.engram as production

    assert Path(production.__file__).read_bytes() == (MODEL / "engram.py").read_bytes()
    assert not torch.cuda.is_initialized()

    class LayerDouble:
        pass

    class HashArithmeticWitness(production.FlashNgramHashState):
        """Only the inner hash arithmetic is doubled; wrapper/op are production."""
        def __init__(self, bias=0):
            torch.nn.Module.__init__(self)
            self.bias = bias

        def prepare_hashes(self, ids, lookback, metadata):
            if metadata is None:
                return ids.new_full((1, ids.numel(), 1), -1, dtype=torch.int32)
            return (ids + metadata["bias"] + self.bias + lookback[0, 0]).reshape(1, -1, 1).int()

    owner = HashArithmeticWitness()
    layer = LayerDouble()
    # Explicit Core registry/context doubles. Same fixture works on the old
    # wrapper so its RED is the frozen profile value, not a missing new API.
    layer._hcu_flash_engram_hash_owner = ref(owner)
    owner._engram_attention_owner_ref = ref(layer)
    ctx = NS(attn_metadata=None, no_compile_layers={"probe.attn": layer})
    operation = getattr(torch.ops.vllm, OP, None)
    cpu_library = None
    if operation is not None:
        assert not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::" + OP, "CPU")
        cpu_library = torch.library.Library("vllm", "IMPL", "CPU")
        cpu_library.impl(OP, production._flash_engram_hashes_impl)

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    lookback = torch.zeros((1, 2), dtype=torch.int32)
    out = torch.empty((1, 4, 1), dtype=torch.int32)
    graphs, frames = [], []

    def backend(graph, example_inputs):
        graphs.append(graph)
        def execute(*args):
            frames.append(args)
            return graph.forward(*args)
        return execute

    def invoke(ids, lookback, out):
        owner.prepare_hashes_with_output(ids, lookback, "probe.attn", out)
        return out

    with patch.object(production, "get_forward_context", lambda: ctx):
        compiled = torch.compile(invoke, backend=backend, fullgraph=True)
        compiled(ids, lookback, out)
        assert len(graphs) == 1 and frames
        saved = frames[-1]
        owners = [owner]
        for bias, owner_bias in [(17, 0), (23, 0), (5, 100)]:
            if owner_bias:
                current = HashArithmeticWitness(owner_bias)
                other_layer = LayerDouble()
                other_layer._hcu_flash_engram_hash_owner = ref(current)
                current._engram_attention_owner_ref = ref(other_layer)
                ctx.no_compile_layers = {"probe.attn": other_layer}
                owners.append(current)
            else:
                current = owner
            ctx.attn_metadata = {"probe.attn": {"bias": bias}}
            ids.add_(5)
            lookback.add_(2)
            expected = current.prepare_hashes(ids, lookback, ctx.attn_metadata["probe.attn"])
            out.fill_(-99)
            # Core executes a cached compiled graph directly; do not let Dynamo
            # recompile against the changed Python context and hide the defect.
            graphs[0](*saved)
            assert torch.equal(out, expected), (
                "Engram compiled replay froze profile metadata instead of reading live context",
                out.flatten().tolist(), expected.flatten().tolist(),
            )

        assert operation is not None
        schema = operation.default._schema
        assert [a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write] == ["output"]
        assert not schema.returns
        with patch.object(production, "get_forward_context",
                          side_effect=AssertionError("Meta kernel read runtime context")):
            with FakeTensorMode() as mode:
                operation(mode.from_tensor(ids), mode.from_tensor(lookback),
                          "probe.attn", mode.from_tensor(out))

        for mode in (CompilationMode.NONE, CompilationMode.VLLM_COMPILE):
            config = CompilationConfig(mode=mode)
            preserved = ["custom::existing_split"]
            config.splitting_ops = preserved.copy()
            vcfg = NS(compilation_config=config, parallel_config=NS(
                all2all_backend="allgather_reducescatter", data_parallel_size=1))
            owner.bind_attention_owner(layer, vcfg)
            owner.bind_attention_owner(layer, vcfg)
            assert config.splitting_ops[:1] == preserved
            assert config.splitting_ops.count("vllm::" + OP) == (mode == CompilationMode.VLLM_COMPILE)
            assert not list(owner.named_parameters())

        default = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
        default.splitting_ops = None
        owner.bind_attention_owner(layer, NS(compilation_config=default, parallel_config=NS(
            all2all_backend="allgather_reducescatter", data_parallel_size=1)))
        assert default.splitting_ops and default.splitting_ops.count("vllm::" + OP) == 1

        foreign = HashArithmeticWitness()
        try:
            foreign.bind_attention_owner(layer, NS(compilation_config=default))
        except RuntimeError:
            pass
        else:
            raise AssertionError("foreign hash owner replaced a live binding")

        dead_layer = LayerDouble()
        dead = HashArithmeticWitness()
        dead.bind_attention_owner(dead_layer, NS(compilation_config=default))
        ctx.no_compile_layers = {"probe.attn": dead_layer}
        del dead
        gc.collect()
        try:
            operation(ids, lookback, "probe.attn", out)
        except RuntimeError:
            pass
        else:
            raise AssertionError("dead hash owner accepted")
    _check_packed_projection(torch, production)
    assert not torch.cuda.is_initialized()
    print("ENGRAM_CPU_RESULT=" + json.dumps(dict(
        graphs=len(graphs), live_replays=3, cuda_initialized=False,
        scope="actual production CUDA/Meta registration and FX replay; CPU inner hash/context doubles",
    )), flush=True)


if __name__ == "__main__" and "--native-cpu-child" in sys.argv:
    _native_cpu_child()
