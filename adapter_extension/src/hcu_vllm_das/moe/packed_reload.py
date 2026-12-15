"""Core requirements for methods retaining packed expert storage."""


def require_update_preflight():
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.reload import inplace, utils

    validate = getattr(utils, "validate_model_weight_update", None)
    if not (
        callable(validate)
        and getattr(inplace, "validate_model_weight_update", None) is validate
        and callable(getattr(QuantizeMethodBase, "validate_weight_update", None))
    ):
        raise RuntimeError(
            "Packed DeepSeek experts require OpenDAS Core with weight update "
            "preflight before checkpoint and kernel reload (e.g. 3e7a4fe); "
            "upstream v0.33.0 alone is not supported"
        )
