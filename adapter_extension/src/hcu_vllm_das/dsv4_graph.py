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
    def create(desc, warmup):
        forward = factory(desc, warmup=warmup)

        @wraps(forward)
        def scoped(mode):
            with capture_scope(desc.cg_mode):
                return forward(mode)

        return scoped

    return create


def matches(config):
    from .dsv4_registration import is_channel_quantization

    return (
        config.model_config.hf_config.model_type == "deepseek_v4"
        and config.parallel_config.all2all_backend == "deepep_auto"
        and is_channel_quantization(config.quant_config)
    )


def create_runner(config, device):
    from .dsv4_runner import HcuV4ModelRunner

    if not uses_gpu_model_runner(config):
        raise ValueError("V4 DeepEP auto requires the official V2 runner")
    return HcuV4ModelRunner(config, device)
