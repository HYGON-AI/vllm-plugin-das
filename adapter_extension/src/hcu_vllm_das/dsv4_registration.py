"""One model/runner owner shared by the optional V4 quantization providers."""

from importlib import import_module
from threading import RLock

_MODELS = {
    "DeepseekV4ForCausalLM": "DeepseekV4ForCausalLM",
    "DeepSeekV4MTPModel": "DeepSeekV4MTP",
    "DSparkDraftModel": "DSparkDeepseekV4ForCausalLM",
}
_QUANT_CONFIGS = {
    "hcu_dsv4_slimquant_w4a8": ("dsv4_slimquant", "HcuDSV4SlimQuantConfig"),
    "hcu_dsv4_channel_fp8": ("dsv4_channel_fp8", "HcuDSV4ChannelFP8Config"),
}
_lock = RLock()
_publication = None
_failed = False


def channel_quant_kind(quant):
    """Check the actual config class; a model name or dtype alone is insufficient."""
    get_name = getattr(quant, "get_name", None)
    route = _QUANT_CONFIGS.get(get_name()) if callable(get_name) else None
    if route is None:
        return None
    module, name = route
    config_cls = getattr(import_module(f"hcu_vllm_das.quantization.{module}"), name)
    return module if isinstance(quant, config_cls) else None


def is_channel_quantization(quant):
    return channel_quant_kind(quant) is not None


def require_publication():
    from hcu_adapter.bridges.vllm_model_runner import require_model_runner_factory
    from vllm.model_executor.models.registry import ModelRegistry

    if _failed or _publication is None:
        raise RuntimeError("V4 shared publication is unavailable; restart")
    entries, runner = _publication
    if any(ModelRegistry.models.get(name) is not entry for name, entry in entries.items()):
        raise RuntimeError("V4 shared model publication changed; restart")
    require_model_runner_factory(runner)
    return entries, runner


def publish():
    """Idempotent across FP8/mixed activation order; reject any foreign owner."""
    global _publication, _failed
    from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory
    from vllm.model_executor.models.registry import ModelRegistry
    from .dsv4_graph import create_runner, matches

    with _lock:
        if _failed:
            raise RuntimeError("V4 shared publication failed; restart")
        if _publication is not None:
            return require_publication()
        for name, class_name in _MODELS.items():
            entry = ModelRegistry.models.get(name)
            if (getattr(entry, "module_name", None) != "vllm.models.deepseek_v4"
                    or getattr(entry, "class_name", None) != class_name):
                raise RuntimeError(f"V4 model {name!r} has an unknown existing owner")
        try:
            runner = register_model_runner_factory(
                "dsv4-channel-quantization", matches=matches, create=create_runner,
            )
            for name, class_name in _MODELS.items():
                ModelRegistry.register_model(
                    name, f"hcu_vllm_das.models.dsv4_dispatch:{class_name}",
                )
            _publication = {name: ModelRegistry.models[name] for name in _MODELS}, runner
            return require_publication()
        except BaseException:
            _failed = True
            raise
