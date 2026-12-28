# SPDX-License-Identifier: Apache-2.0
"""Standard HY4 VL/DFly bindings around v0.36 backbones."""

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.models.hy_v4.amd import model as native

from ... import hy4_ihc_launch
from .attention import (
    HYV4StandardAttention,
    verify_stock_anchor,
)
from .weight_utils import filter_target_weights

_STOCK_DECODER_INIT = native.HYV4DecoderLayer.__init__
_STOCK_MODEL_INIT = native.HYV4Model.__init__
_STOCK_MODEL_FORWARD = native.HYV4Model.forward
_STOCK_LM_LOAD = native.HYV4ForCausalLM.load_weights
verify_stock_anchor(_STOCK_DECODER_INIT,
                    "f09671a30f53a46811fa54c5a638df1dbad5d73f3a609d2fc7efca4547b9bc17")
verify_stock_anchor(_STOCK_MODEL_INIT,
                    "213efd33bc66cd268dadb7a300bd30eec817a10b644c7cef9fe2df0c1897d9a2")


def require_execution_mode(vllm_config):
    compilation = vllm_config.compilation_config
    if (
        vllm_config.model_config.enforce_eager
        and compilation.mode == CompilationMode.NONE
        and compilation.cudagraph_mode == CUDAGraphMode.NONE
    ):
        return
    from .decode_graph import enabled
    if enabled(vllm_config):
        return
    raise ValueError(
        "Standard HY4 VL/DFly requires explicit eager execution or the opt-in "
        "text DP16/EP16 LL FULL_AND_PIECEWISE target with an eager DFly draft"
    )


def check_stock_model_anchors():
    if (
        native.HYV4DecoderLayer.__init__ is not _STOCK_DECODER_INIT
        or native.HYV4Model.__init__ is not _STOCK_MODEL_INIT
        or native.HYV4Model.forward is not _STOCK_MODEL_FORWARD
        or native.HYV4ForCausalLM.load_weights is not _STOCK_LM_LOAD
        or native.HYV4Model.decoder_layer_cls
        is not native.HYV4DecoderLayer
        or native.HYV4DecoderLayer.attention_cls
        is not native.HYV4MLAAttention
    ):
        raise RuntimeError("HY4 stock model code/global owner changed")


class HYV4StandardDecoderLayer(native.HYV4DecoderLayer):
    attention_cls = HYV4StandardAttention


class HYV4StandardTunedDecoderLayer(hy4_ihc_launch.TunedDecoder):
    attention_cls = HYV4StandardAttention


class HYV4StandardModel(native.HYV4Model):
    decoder_layer_cls = HYV4StandardDecoderLayer
    tuned_decoder_layer_cls = HYV4StandardTunedDecoderLayer

    def __init__(self, *, vllm_config, prefix=""):
        check_stock_model_anchors()
        require_execution_mode(vllm_config)
        if not vllm_config.model_config.enforce_eager:
            import torch
            from vllm.platforms import current_platform
            if current_platform.device_name != "hcu":
                raise ValueError("Standard HY4 decode Graph requires an HCU worker")
            properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            if properties.gcnArchName.split(":")[0] != "gfx938":
                raise ValueError("Standard HY4 decode Graph requires a gfx938 worker")
        from .pd_runtime import runtime_role
        runtime_role(vllm_config)
        if vllm_config.lora_config is not None:
            raise ValueError("Standard HY4 VL/DFly does not admit LoRA")
        if vllm_config.attention_config.hisparse_config is not None:
            raise ValueError("Standard HY4 VL/DFly does not admit HiSparse")
        if hy4_ihc_launch.selected(vllm_config):
            self.decoder_layer_cls = self.tuned_decoder_layer_cls
        super().__init__(vllm_config=vllm_config, prefix=prefix)


class HYV4ForCausalLM(native.HYV4ForCausalLM):
    model_cls = HYV4StandardModel

    def load_weights(self, weights):
        check_stock_model_anchors()
        return super().load_weights(filter_target_weights(weights))
