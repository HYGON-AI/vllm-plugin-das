from types import SimpleNamespace as NS
from unittest.mock import patch
import pytest
import torch
from hcu_vllm_das.strict_preload import ipc_loader as loader


class Layer(torch.nn.Module):
    kv_lora_rank = 512
    is_aiter_triton_fp4_bmm_enabled = False
    is_aiter_triton_fp8_bmm_enabled = False
    dcp_q_replicate = False
    num_heads = 32
    v_head_dim = 128
    qk_nope_head_dim = 128


@pytest.mark.parametrize("fault", [None, "wrong_owner", "wrong_leaf", "missing", "dtype", "foreign"])
def test_layout(fault):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Layer(), Layer()])
    model._active_layers = torch.nn.ModuleList(model.layers)
    cfg = NS(quantization="hcu_glm5next_pd_channel_fp8", dtype=torch.bfloat16)
    entries, aliases = {}, {}
    for i in range(2):
        for key, shape in [("W_UV", (32,512,128)), ("W_UK_T",(32,128,512))]:
            name = f"layers.{i}.{key}"
            entries[name] = NS(layout=lambda shape=shape: ("param", shape, torch.bfloat16))
            aliases["_active_"+name] = name
    if fault == "wrong_owner":
        aliases["_active_layers.1.W_UV"] = "layers.0.W_UV"
    if fault == "wrong_leaf":
        aliases["_active_layers.1.W_UV"] = "layers.1.W_UK_T"
    if fault == "missing":
        del entries["layers.0.W_UK_T"]
    if fault == "dtype":
        cfg.dtype = torch.float32
    if fault == "foreign":
        cfg.quantization = "compressed-tensors"
    state = NS(entries=entries, aliases=aliases, quant_changes={})
    with patch("vllm.model_executor.layers.attention.mla_attention.MLAAttention", Layer):
        if fault is None:
            loader._check_tensor_layout(model, state, initial=True, model_config=cfg)
        else:
            with pytest.raises(loader.CacheConfigMismatchError):
                loader._check_tensor_layout(model, state, initial=True, model_config=cfg)
