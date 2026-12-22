# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PLE regression tests moved from the vLLM working tree.

Run against the linked vLLM checkout with its tests directory on PYTHONPATH.
"""
import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
import hcu_vllm_das.qwen4.ple as ngram_embedding_module
from vllm.config import EngramConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory, init_distributed_environment, initialize_model_parallel
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload, record_metadata_for_reloading
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.models.qwen4_exp.amd import ple_layer as amd_ple_layer
from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEEmbeddingMethod, Qwen4ExpPLEFp8EmbeddingMethod, Qwen4ExpPLEPinnedHostEmbedding, Qwen4ExpPLEUnquantizedEmbeddingMethod
from vllm.platforms import current_platform
from hcu_vllm_das.qwen4.ple_nvidia import HcuQwen4NGramEmbedding as Qwen4ExpNGramEmbedding
from hcu_vllm_das.qwen4.ple_amd import HcuQwen4NGramEmbedding as AmdNGramEmbedding
from hcu_vllm_das.qwen4.ple import from_quant_config

@pytest.fixture(autouse=True)
def plugin_ple_overrides(monkeypatch):
    monkeypatch.setattr(Qwen4ExpPLEEmbeddingMethod, "from_quant_config", staticmethod(from_quant_config))
    monkeypatch.setattr(amd_ple_layer, "Qwen4ExpNGramEmbedding", AmdNGramEmbedding)


def test_ple_weight_error_display():
    import traceback
    from types import SimpleNamespace

    from hcu_vllm_das.qwen4._diagnostics import display_path

    loader = AmdNGramEmbedding.load_weights
    layer = SimpleNamespace(
        layer_multipliers=torch.zeros(4),
        ngram_heads_offsets=torch.zeros(1),
        ngram_heads_vocab_sizes=torch.zeros(1),
        ngram_embedding=object(),
        split_ngram_parts=2,
    )
    with pytest.raises(ValueError, match="Shape mismatch") as caught:
        loader(layer, [("layer_multipliers", torch.zeros(3))])
    rendered = "".join(traceback.format_exception(caught.value))
    assert "expected (4,), got (3,)" in rendered
    assert display_path(rendered) == rendered

    with pytest.raises(ValueError, match="shard index 2") as caught:
        loader(layer, [("ngram_embedding.shard_2.weight", torch.ones(1))])
    rendered = "".join(traceback.format_exception(caught.value))
    assert display_path(rendered) == rendered

    # A subsequent valid load still updates the buffer and reports its name.
    weights = iter([("layer_multipliers", torch.ones(4))])
    assert loader(layer, weights) == {"layer_multipliers"}
    assert torch.equal(layer.layer_multipliers, torch.ones(4))


def _host_reload_config(path):
    hf_config = Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        ple_layer_ids=[1],
        eos_token_id=2,
    )
    hf_config.save_pretrained(path)
    return VllmConfig(
        model_config=ModelConfig(
            model=str(path),
            skip_tokenizer_init=True,
            max_model_len=64,
            dtype="float32",
            enforce_eager=True,
        ),
        engram_config=EngramConfig(cpu_offload=True, dp_shared_memory=False),
    )


def _make_host_reload_module(backend: str, vocab_base: int, parts: int):
    config = Qwen4ExpTextConfig(
        vocab_size=128,
        eos_token_id=2,
        ngram_size=2,
        heads_per_ngram=1,
        ngram_vocab_size_base=vocab_base,
        make_ngram_vocab_size_divisible_by=1,
        split_ngram_parts=parts,
        ple_embedding_dtype=None,
    )
    kwargs = dict(
        config=config,
        embedding_dim=4,
        ple_dense_layer_id=0,
        max_total_tokens=4,
        data_parallel_rank=0,
        prefix="host_reload_test",
        params_dtype=torch.float32,
    )
    with torch.device(current_platform.device_type):
        if backend == "amd":
            module = amd_ple_layer.Qwen4ExpNGramEmbedding(
                **kwargs, layer_name="host_reload_test"
            )
        else:
            module = Qwen4ExpNGramEmbedding(**kwargs)
        record_metadata_for_reloading(module)
    assert isinstance(module.ngram_embedding, Qwen4ExpPLEPinnedHostEmbedding)
    return module


def _host_reload_shards(module, source):
    rows = module.ngram_embedding.org_vocab_size
    size = (rows + module.split_ngram_parts - 1) // module.split_ngram_parts
    for shard in range(module.split_ngram_parts):
        begin = shard * size
        yield f"ngram_embedding.shard_{shard}.weight", source[begin : begin + size]


@pytest.mark.parametrize("backend", ["amd", "nvidia"], ids=["hcu", "nvidia"])
def test_pinned_ple_reload_avoids_a_full_accelerator_table(
    dist_init, tmp_path, backend
):
    """Reload must retain host placement as well as pinned/UVA storage and values."""
    config = _host_reload_config(tmp_path)
    with set_current_vllm_config(config):
        module = _make_host_reload_module(backend, vocab_base=131071, parts=8)
        embedding = module.ngram_embedding
        original = embedding.weight
        host_pointer = original.data_ptr()
        uva_pointer = embedding._uva_weight.data_ptr()
        initial = torch.arange(
            original.numel(), dtype=torch.float32, device="cpu"
        ).reshape(original.shape)
        module.load_weights(_host_reload_shards(module, initial))
        source = initial * 2 + 1
        torch.accelerator.synchronize()
        baseline = torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        initialize_layerwise_reload(module)
        loaded = module.load_weights(_host_reload_shards(module, source))
        finalize_layerwise_reload(module, model_config=None)
        torch.accelerator.synchronize()
        extra = torch.accelerator.max_memory_allocated() - baseline
        table_bytes = original.numel() * original.element_size()
        assert extra < table_bytes, (extra, table_bytes)
        assert loaded == {"ngram_embedding.weight"}
        assert embedding.weight is original and original.is_pinned()
        assert original.data_ptr() == host_pointer
        assert embedding._uva_weight.data_ptr() == uva_pointer
        torch.testing.assert_close(original, source, atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["amd", "nvidia"], ids=["hcu", "nvidia"])
def test_pinned_ple_reload_does_not_buffer_nonoverlapping_shards(
    dist_init, tmp_path, backend
):
    """Valid empty shards must not accumulate in the deferred layerwise loader."""
    config = _host_reload_config(tmp_path)
    with set_current_vllm_config(config):
        module = _make_host_reload_module(backend, vocab_base=2, parts=8)
        original = module.ngram_embedding.weight
        source = torch.arange(
            original.numel(), dtype=torch.float32, device="cpu"
        ).reshape(original.shape)
        module.load_weights(_host_reload_shards(module, source))
        initialize_layerwise_reload(module)
        observations: list[int] = []

        def reversed_shards():
            shards = list(_host_reload_shards(module, source))
            for name, tensor in reversed(shards):
                if tensor.numel() and not observations:
                    info = get_layerwise_info(module.ngram_embedding)
                    observations.append(len(info.loaded_weights))
                yield name, tensor

        loaded = module.load_weights(reversed_shards())
        finalize_layerwise_reload(module, model_config=None)
        assert observations == [0]
        assert loaded == {"ngram_embedding.weight"}
        assert module.ngram_embedding.weight is original and original.is_pinned()
        torch.testing.assert_close(original, source, atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["amd", "nvidia"], ids=["hcu", "nvidia"])
@pytest.mark.parametrize("hash_first", [True, False])
def test_pinned_ple_reload_updates_serialized_hash_buffers(
    dist_init, tmp_path, backend, hash_first
):
    """Reported loaded buffers must contain new values in the original storage."""
    with set_current_vllm_config(_host_reload_config(tmp_path)):
        module = _make_host_reload_module(backend, vocab_base=17, parts=8)
        names = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        initial = {name: getattr(module, name).cpu().clone() for name in names}
        initial["layer_multipliers"] += 2
        initial["ngram_heads_vocab_sizes"] -= 2
        initial["ngram_heads_offsets"] += 1
        values = torch.arange(
            module.ngram_embedding.weight.numel(), dtype=torch.float32, device="cpu"
        ).reshape(module.ngram_embedding.weight.shape)
        weights = list(_host_reload_shards(module, values))
        module.load_weights(list(initial.items()) + weights)
        originals = {name: getattr(module, name) for name in names}
        pointers = {name: tensor.data_ptr() for name, tensor in originals.items()}
        for name, tensor in initial.items():
            torch.testing.assert_close(originals[name].cpu(), tensor, rtol=0, atol=0)
        expected = {name: tensor.clone() for name, tensor in initial.items()}
        expected["layer_multipliers"] += 2
        expected["ngram_heads_vocab_sizes"] -= 2
        expected["ngram_heads_offsets"] += 1
        assert torch.all(expected["ngram_heads_vocab_sizes"] > 0)
        assert torch.all(
            expected["ngram_heads_offsets"] + expected["ngram_heads_vocab_sizes"]
            <= module.ngram_embedding.org_vocab_size
        )
        hashes = list(expected.items())
        checkpoint = hashes + weights if hash_first else weights + hashes
        initialize_layerwise_reload(module)
        loaded = module.load_weights(checkpoint)
        finalize_layerwise_reload(module, model_config=None)
        assert loaded == {*names, "ngram_embedding.weight"}
        for name, tensor in expected.items():
            assert getattr(module, name) is originals[name]
            assert getattr(module, name).data_ptr() == pointers[name]
            torch.testing.assert_close(
                getattr(module, name).cpu(), tensor, rtol=0, atol=0
            )


class _CustomPLEConfig(Fp8Config):
    def get_embedding_method(self, prefix, embedding_method_base):
        if embedding_method_base is Qwen4ExpPLEEmbeddingMethod and prefix.endswith(
            ".custom_ngram_embedding"
        ):
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        return None


@pytest.mark.parametrize("ignored_shard", [0, 1])
def test_ct_ple_rejects_partially_ignored_shards(ignored_shard) -> None:
    """One runtime table cannot combine quantized and unquantized shards."""
    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
    config = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "config_groups": {
                "fp8": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                }
            },
            "ignore": [f"{prefix}.shard_{ignored_shard}"],
        }
    )
    with pytest.raises(ValueError, match="PLE shards must use the same"):
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            config, prefix, split_ngram_parts=2
        )


def test_ct_ple_shard_ignores_override_parent_target() -> None:
    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
    config = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "config_groups": {
                "fp8": {
                    "targets": [r"re:.*ngram_embedding(?:\.shard_\d+)?$"],
                    "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                }
            },
            "ignore": [r"re:.*ngram_embedding\.shard_\d+$"],
        }
    )
    selected = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
        config, prefix, split_ngram_parts=2
    )
    assert isinstance(selected, Qwen4ExpPLEUnquantizedEmbeddingMethod)


@pytest.mark.parametrize("parts", [1, 2])
def test_ct_ple_matches_only_actual_shard_schemes(parts) -> None:
    prefix = "model.layers.0.ple.ple_embedding.ngram_embedding"
    config = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "config_groups": {
                "per_tensor": {
                    "targets": [f"{prefix}.shard_1"],
                    "weights": {"num_bits": 8, "type": "float", "strategy": "tensor"},
                },
                "per_row": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                },
            },
        }
    )
    if parts == 1:
        selected = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            config, prefix, split_ngram_parts=parts
        )
        assert isinstance(
            selected, ngram_embedding_module.Qwen4ExpPLEChannelFp8EmbeddingMethod
        )
    else:
        with pytest.raises(ValueError, match="PLE shards must use the same"):
            Qwen4ExpPLEEmbeddingMethod.from_quant_config(
                config, prefix, split_ngram_parts=parts
            )


@pytest.mark.parametrize("storage", ["int8", "channel_fp8"])
def test_nvidia_ple_rejects_per_row_storage_before_allocation(storage) -> None:
    config = Qwen4ExpTextConfig(
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=5,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        ple_embedding_dtype="int8" if storage == "int8" else None,
        eos_token_id=0,
        vocab_size=64,
    )
    quant = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "config_groups": {
                "fp8": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                }
            },
        }
    )
    with (
        torch.device("cpu"),
        set_current_vllm_config(VllmConfig()),
        pytest.raises(NotImplementedError, match="Row-scaled.*NVIDIA"),
    ):
        Qwen4ExpNGramEmbedding(
            config,
            embedding_dim=6,
            ple_dense_layer_id=0,
            max_total_tokens=4,
            data_parallel_rank=0,
            prefix="model.layers.0.ple.ple_embedding",
            quant_config=quant,
            params_dtype=torch.bfloat16,
        )


def test_custom_ple_quantization_selects_provider_for_its_prefix() -> None:
    """A registered format may select its PLE method without replacing the model."""
    config = _CustomPLEConfig()
    selected = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
        config, "model.layers.1.ple.custom_ngram_embedding"
    )
    assert type(selected) is Qwen4ExpPLEUnquantizedEmbeddingMethod
    default = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
        config, "model.layers.1.ple.other_embedding"
    )
    assert type(default) is Qwen4ExpPLEFp8EmbeddingMethod


def test_custom_ple_quantization_preserves_explicit_storage_override() -> None:
    config = _CustomPLEConfig()
    selected = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
        config, "model.layers.1.ple.custom_ngram_embedding", "float8_e4m3fn"
    )
    assert type(selected) is Qwen4ExpPLEFp8EmbeddingMethod


def test_custom_ple_quantization_rejects_an_incompatible_method() -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class InvalidPLEConfig(Fp8Config):
        def get_embedding_method(self, prefix, embedding_method_base):
            return UnquantizedLinearMethod()

    with pytest.raises(TypeError, match="Qwen4ExpPLEEmbeddingMethod"):
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            InvalidPLEConfig(), "model.layers.1.ple.ngram_embedding"
        )


def test_amd_per_row_reload_discards_empty_shards_before_buffering(tmp_path):
    """Both row weights and scales bypass deferred loading for empty shards."""
    from contextlib import ExitStack

    from vllm.config import DeviceConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with ExitStack() as stack:
        stack.enter_context(
            set_current_vllm_config(
                VllmConfig(
                    model_config=_host_reload_config(tmp_path).model_config,
                    device_config=DeviceConfig(device="cpu"),
                    engram_config=EngramConfig(
                        cpu_offload=False, dp_shared_memory=False
                    ),
                )
            )
        )
        stack.callback(cleanup_dist_env_and_memory)
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method="file://" + str(tmp_path / "row-reload-store"),
        )
        initialize_model_parallel(1, 1, backend="gloo")
        quant = CompressedTensorsConfig.from_config(
            {
                "format": "float-quantized",
                "config_groups": {
                    "fp8": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 8,
                            "type": "float",
                            "strategy": "channel",
                        },
                        "input_activations": {
                            "num_bits": 8,
                            "type": "float",
                            "strategy": "token",
                            "dynamic": True,
                        },
                    }
                },
            }
        )
        config = Qwen4ExpTextConfig(
            ngram_size=3,
            heads_per_ngram=1,
            ngram_vocab_size_base=5,
            make_ngram_vocab_size_divisible_by=8,
            split_ngram_parts=128,
            ple_embed_dim=6,
            ple_embedding_dtype="int8",
            eos_token_id=0,
            vocab_size=64,
        )
        with torch.device("cpu"):
            module = amd_ple_layer.Qwen4ExpNGramEmbedding(
                config,
                embedding_dim=6,
                ple_dense_layer_id=0,
                max_total_tokens=4,
                prefix="model.layers.0.ple.ple_embedding",
                layer_name="row_reload_test",
                quant_config=quant,
                params_dtype=torch.bfloat16,
            )
        embedding = module.ngram_embedding
        rows = embedding.org_vocab_size
        size = (rows + config.split_ngram_parts - 1) // config.split_ngram_parts
        codes = (torch.arange(rows * 3).reshape(rows, 3) % 11 - 5).to(torch.int8)
        scales = torch.full((rows, 1), 0.25)
        shards = [
            (
                f"ngram_embedding.shard_{index}.{name}",
                value[index * size : (index + 1) * size],
            )
            for index in range(config.split_ngram_parts)
            for name, value in (("weight", codes), ("weight_scale", scales))
        ]
        module.load_weights(shards)
        record_metadata_for_reloading(module)
        original = embedding.weight
        initialize_layerwise_reload(module)
        observations: list[int] = []

        def reversed_shards():
            for name, value in reversed(shards):
                if value.numel() and not observations:
                    observations.append(
                        len(get_layerwise_info(embedding).loaded_weights)
                    )
                yield name, value

        loaded = module.load_weights(reversed_shards())
        finalize_layerwise_reload(module, model_config=None)
        assert observations == [0]
        assert loaded == {"ngram_embedding.weight", "ngram_embedding.weight_scale"}
        assert embedding.weight is original
        torch.testing.assert_close(embedding.weight[:rows], codes, rtol=0, atol=0)
        torch.testing.assert_close(
            embedding.weight_scale[:rows], scales, rtol=0, atol=0
        )


@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.parametrize("storage", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Device/Graph/UVA lookup requires CUDA or ROCm",
)
def test_amd_per_row_ple_streams_scales_and_replays(
    dist_init, tmp_path, cpu_offload, storage
):
    """Shard-local row scales survive loading and changed-input Graph replay."""
    quant = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "config_groups": {
                "fp8": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "token",
                        "dynamic": True,
                    },
                }
            },
            "ignore": [r"re:.*\.ple\.(?!ple_embedding\.ngram_embedding\.shard_\d+$).*"],
        }
    )
    config = Qwen4ExpTextConfig(
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=5,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        ple_embed_dim=6,
        ple_layer_ids=[1],
        ple_embedding_dtype="int8" if storage == torch.int8 else None,
        eos_token_id=0,
        vocab_size=64,
    )
    Qwen4ExpConfig(
        text_config=config.to_dict(), architectures=["Qwen4ExpForConditionalGeneration"]
    ).save_pretrained(tmp_path)
    with (
        set_current_vllm_config(
            VllmConfig(
                model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True),
                engram_config=EngramConfig(cpu_offload=cpu_offload),
            )
        ),
        torch.device("cuda:0"),
    ):
        module = amd_ple_layer.Qwen4ExpNGramEmbedding(
            config,
            embedding_dim=6,
            ple_dense_layer_id=0,
            max_total_tokens=4,
            prefix="model.layers.0.ple.ple_embedding",
            layer_name="test.ple",
            quant_config=quant,
            params_dtype=torch.bfloat16,
        )
    embedding = module.ngram_embedding
    assert embedding.weight.dtype == storage
    rows = embedding.org_vocab_size
    with pytest.raises(ValueError, match="missing or invalid row scales"):
        embedding.quant_method.process_weights_after_loading(embedding)
    weight = (torch.arange(rows * 3).reshape(rows, 3) % 11 - 5).to(storage)
    scales = (torch.arange(rows).reshape(rows, 1) % 4 + 1).float() * 0.01234567
    split = (rows + 1) // 2
    for index, (w, s) in enumerate(zip(weight.split(split), scales.split(split))):
        # Scale-before-weight, streamed one tensor per loader invocation.
        for key, value in (("weight_scale", s), ("weight", w)):
            module.load_weights(iter([(f"ngram_embedding.shard_{index}.{key}", value)]))
    embedding.quant_method.process_weights_after_loading(embedding)
    ids = torch.tensor([[0, rows - 1], [1, 2]], device="cuda:0")
    lookup = embedding.sync_lookup if cpu_offload else embedding
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lookup(ids)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = lookup(ids)
    pointer = output.data_ptr()
    for values in ([[0, rows - 1], [1, 2]], [[3, 4], [rows - 1, 0]]):
        ids.copy_(torch.tensor(values, device="cuda:0"))
        graph.replay()
        reference = F.embedding(torch.tensor(values), weight.float() * scales).to(
            torch.bfloat16
        )
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        assert output.data_ptr() == pointer
