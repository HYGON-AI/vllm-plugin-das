"""Provide load-scoped channel scale aliases without mutating a live module."""

from contextvars import ContextVar
import os

_loading = ContextVar("dsv4_channel_scale_loading", default=None)


def _aliases(parameters):
    names = {name for name, _ in parameters}
    return {
        name + "_inv": name for name, _ in parameters
        if (name == "weight_scale" or name.endswith((".weight_scale", "_weight_scale")))
        and name + "_inv" not in names
    }


class ChannelScaleParameters:
    def named_parameters(self, *args, **kwargs):
        parameters = super().named_parameters(*args, **kwargs)
        if _loading.get() != (os.getpid(), self):
            yield from parameters
            return
        parameters = tuple(parameters)
        aliases = _aliases(parameters)
        for name, parameter in parameters:
            yield name, parameter
            alias = name + "_inv"
            if alias in aliases:
                yield alias, parameter


def load_channel_scales(module, original, weights):
    aliases = _aliases(tuple(module.named_parameters()))
    token = _loading.set((os.getpid(), module))
    try:
        loaded = original(module, weights)
        return {aliases.get(name, name) for name in loaded}
    finally:
        _loading.reset(token)
