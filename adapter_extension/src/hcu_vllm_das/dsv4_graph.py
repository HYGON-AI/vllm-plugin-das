"""Carry the Core descriptor only around plugin-owned capture callbacks."""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_capture_mode = ContextVar("hcu_dsv4_capture_mode", default=None)


def capture_mode():
    return _capture_mode.get()


@contextmanager
def capture_scope(mode):
    token = _capture_mode.set(mode)
    try:
        yield
    finally:
        _capture_mode.reset(token)


def scoped_factory(factory):
    @wraps(factory)
    def create(desc, *args, **kwargs):
        # Core 0.36 prepares fresh inputs by calling factory(desc) again
        # after warmup. Only pass a warmup flag if the caller supplied it.
        forward = factory(desc, *args, **kwargs)

        @wraps(forward)
        def scoped(mode):
            with capture_scope(desc.cg_mode):
                return forward(mode)

        return scoped

    return create


def matches(config):
    from .dsv4_registration import is_channel_quantization

    if config.parallel_config.all2all_backend != "deepep_auto":
        return False
    if config.model_config.hf_config.model_type == "deepseek_v4":
        return is_channel_quantization(config.quant_config)
    # The capture intent is required during warmup (Core runs it in NONE).
    # Match concrete channel configs, never a model path or an INT4 dtype.
    from .quantization.channel_w4a8 import ChannelW4A8Config
    from .quantization.ct_w4a8 import HcuDSV41CTW4A8Config
    from .quantization.dsv41_channel_fp8 import HcuDSV41ChannelFP8Config

    return isinstance(config.quant_config, (
        ChannelW4A8Config, HcuDSV41CTW4A8Config, HcuDSV41ChannelFP8Config))


def create_runner(config, device):
    from .dsv4_runner import HcuV4ModelRunner

    if not uses_gpu_model_runner(config):
        raise ValueError("V4 DeepEP auto requires the official V2 runner")
    return HcuV4ModelRunner(config, device)
