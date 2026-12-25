# SPDX-License-Identifier: Apache-2.0
"""Single-node PCP8/EP8 producer using dynamic DeepEP HT."""


def _pcp_runtime():
    if __package__:
        from importlib import import_module

        return import_module(".pcp_runtime", __package__)
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("pcp_runtime.py")
    spec = importlib.util.spec_from_file_location("pcp_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def requested(config):
    parallel = getattr(config, "parallel_config", None)
    return (_pcp_runtime().requested(config)
            and getattr(parallel, "tensor_parallel_size", None) == 1
            and getattr(parallel, "prefill_context_parallel_size", None) == 8
            and getattr(parallel, "enable_expert_parallel", False) is True
            and getattr(parallel, "all2all_backend", None) == "deepep_high_throughput")


def validate_topology(config):
    p, model = config.parallel_config, config.model_config
    hf = model.hf_text_config
    dimensions = (p.tensor_parallel_size, p.prefill_context_parallel_size,
                  p.data_parallel_size, p.data_parallel_size_local,
                  p.pipeline_parallel_size, p.decode_context_parallel_size)
    geometry = dict(hidden_size=3072, routed_expert_hidden_size=1536,
                    moe_intermediate_size=1536, n_routed_experts=512,
                    num_experts_per_tok=16)
    if (not requested(config)
            or any(type(value) is not int for value in dimensions)
            or dimensions != (1, 8, 1, 1, 1, 1)
            or type(p.data_parallel_rank) is not int or p.data_parallel_rank != 0
            or p.enable_expert_parallel is not True
            or p.all2all_backend != "deepep_high_throughput"
            or getattr(hf, "flash_deepep_native1536", False)
            or str(model.dtype) != "torch.bfloat16" or model.enable_prompt_embeds
            or any(type(getattr(hf, name, None)) is not int
                   or getattr(hf, name) != value for name, value in geometry.items())):
        raise ValueError("Flash PCP HT requires explicit TP1/PCP8/EP8, DP/PP/DCP=1 "
                         "and the real BF16 latent1536 W4A8 model")


def validate_config(config, *, require_splitting=False, breakable=False):
    from .ht_prefill_graph import validate_config as validate_graph
    from .quantization import _validate_aiter_w4a8_weight_residency

    validate_topology(config)
    validate_graph(config, require_splitting=require_splitting, breakable=breakable)
    if _validate_aiter_w4a8_weight_residency(config):
        raise ValueError("Flash PCP HT does not admit CPU weight migration")
