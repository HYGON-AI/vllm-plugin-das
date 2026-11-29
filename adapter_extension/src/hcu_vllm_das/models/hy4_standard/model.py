# SPDX-License-Identifier: Apache-2.0
"""Standard HY4 VL/DFly bindings around unchanged stock c440 backbones."""

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.models.hy_v4.amd import model as native

from ... import hy4_ihc_launch
from ...hy4_constructor import bind_constructor
from ...hy4_indexer_loader import load_indexer_wk
from .attention import (
    HYV4StandardAttention,
    bind_stock_constructor,
    raw_constructor,
)
from .weight_utils import filter_target_weights

_STOCK_DECODER_INIT = native.HYV4DecoderLayer.__init__
_STOCK_MODEL_INIT = native.HYV4Model.__init__
_STOCK_MODEL_FORWARD = native.HYV4Model.forward
_STOCK_LM_LOAD = native.HYV4ForCausalLM.load_weights
_BOUND_DECODER_INIT = bind_stock_constructor(
    _STOCK_DECODER_INIT,
    "23f13c4ac55911256dd824d311527ce8fbeb1d4d2d90ccad55f9c7d0affc189e",
    {"HYV4MLAAttention": HYV4StandardAttention},
)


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
        or raw_constructor(_STOCK_MODEL_INIT).__globals__["HYV4DecoderLayer"]
        is not native.HYV4DecoderLayer
        or _STOCK_DECODER_INIT.__globals__["HYV4MLAAttention"]
        is not HYV4StandardAttention.__bases__[0]
    ):
        raise RuntimeError("HY4 stock model code/global owner changed")


class HYV4StandardDecoderLayer(native.HYV4DecoderLayer):
    __init__ = _BOUND_DECODER_INIT


class HYV4StandardTunedDecoderLayer(hy4_ihc_launch.TunedDecoder):
    # Keep standard attention/cache ownership while reusing the existing
    # optional HC constructor and native forward launch policy.
    __init__ = bind_stock_constructor(
        _STOCK_DECODER_INIT,
        "23f13c4ac55911256dd824d311527ce8fbeb1d4d2d90ccad55f9c7d0affc189e",
        {"HYV4MLAAttention": HYV4StandardAttention,
         "HYV4HCLayer": hy4_ihc_launch.TunedHCLayer},
    )


_BOUND_MODEL_INIT = bind_stock_constructor(
    _STOCK_MODEL_INIT,
    "c629c45638077b0c3f7634e1bf52979b5522c7acec8d113bc1da361125f537c0",
    {"HYV4DecoderLayer": HYV4StandardDecoderLayer},
)
_BOUND_TUNED_MODEL_INIT = bind_stock_constructor(
    _STOCK_MODEL_INIT,
    "c629c45638077b0c3f7634e1bf52979b5522c7acec8d113bc1da361125f537c0",
    {"HYV4DecoderLayer": HYV4StandardTunedDecoderLayer},
)


class HYV4StandardModel(native.HYV4Model):
    load_weights = bind_constructor(
        native.HYV4Model.load_weights, {"_try_load_fp8_indexer_wk": load_indexer_wk}
    )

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
        constructor = (
            _BOUND_TUNED_MODEL_INIT
            if (vllm_config.model_config.enforce_eager
                and hy4_ihc_launch.selected(vllm_config))
            else _BOUND_MODEL_INIT
        )
        constructor(self, vllm_config=vllm_config, prefix=prefix)
        self.dfly_enabled = (
            getattr(vllm_config.speculative_config, "method", None) == "dfly"
        )

    def embed_input_ids(self, input_ids):
        if self.dfly_enabled:
            input_ids = input_ids.clamp_min(0)
        return super().embed_input_ids(input_ids)


class HYV4ForCausalLM(native.HYV4ForCausalLM):
    __init__ = bind_constructor(
        native.HYV4ForCausalLM.__init__, {"HYV4Model": HYV4StandardModel}
    )

    def load_weights(self, weights):
        check_stock_model_anchors()
        return super().load_weights(filter_target_weights(weights))
