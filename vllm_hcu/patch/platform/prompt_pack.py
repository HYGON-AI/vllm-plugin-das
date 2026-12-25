# SPDX-License-Identifier: Apache-2.0
"""Provide the pure-prompt packer only when the optional provider is loaded."""

from types import ModuleType

_TARGET = "vllm_hcu.gfx936_fusions.attention.compact_prefill"
# The positional arguments and E5M2 page geometry belong to this declaration.
_PACK_ABI = "4a6bb4d26ea42bd5a53705edd351d13aea3a6f18a0b8497552cc3a54c85d31f0"


class _PromptPack:
    def __init__(self, kernel, unavailable):
        self.kernel = kernel
        self.unavailable = unavailable

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            try:
                return self.kernel[grid](*args, **kwargs)
            except self.unavailable:
                # The provider checks cache spans before calling _pack.
                # Mixed batches still need the provider's native decode path.
                from vllm_hcu.platforms.envs import custom_ops_enabled

                if len(args) != 20 or args[9] != 0 or not custom_ops_enabled():
                    raise
                from vllm_hcu.ops.qwen_prompt_pack import pack_prompt

                return pack_prompt[grid](*args, **kwargs)

        return launch


def install(module: ModuleType) -> None:
    kernel = getattr(module, "_pack", None)
    if getattr(kernel, "hash", None) != _PACK_ABI:
        return
    from vllm_hcu.gfx936_fusions.aot import BinaryUnavailable

    module._pack = _PromptPack(kernel, BinaryUnavailable)


def register() -> None:
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR

    IMPORT_COORDINATOR.register_callback(
        "platform.qwen_prompt_pack", _TARGET, install, targets=(_TARGET + "._pack",)
    )
