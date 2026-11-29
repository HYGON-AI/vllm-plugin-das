# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in adaptations for the Qwen 27B FP8 and MTP paths on vLLM 0.28.1."""

from __future__ import annotations

import __future__
import ast
import functools
import hashlib
import inspect
import linecache
import os
import textwrap
from types import ModuleType

from vllm_hcu.patch.import_coordinator import ExactImportCoordinator, ImportRegistration

from .qwen27b_deltas import FUNCTION_DELTAS

_PREFIX = "VLLM_HCU_QWEN27B_"
_PATCH_PREFIX = "worker.qwen27b."
_MTP = "vllm.v1.worker.gpu.spec_decode.mtp.speculator"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.speculator"
_WORKER = "vllm.v1.worker.gpu_worker"
_RUNNER = "vllm.v1.worker.gpu.model_runner"
_FP8_HEAD = "DECODE_FP8_DRAFT_HEAD"
_MTP_FLAGS = ("B1_PAD_DRAFT_HEAD", _FP8_HEAD)
_MODULE_FLAGS = {
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": (
        "FP8_FUSIONS", "DECODE_O_FP8", "DECODE_GDN_PACK", "DECODE_GDN_VERIFY",
    ),
    "vllm.model_executor.models.qwen3_next": (
        "FP8_FUSIONS", "DECODE_O_FP8", "DECODE_QK_ROPE",
    ),
    "vllm.model_executor.models.qwen3_5": ("FP8_FUSIONS",),
    "vllm.v1.sample.ops.topk_topp_triton": ("DECODE_SAMPLER_TILE",),
    _MTP: _MTP_FLAGS,
    _SPECULATOR: _MTP_FLAGS,
    _WORKER: (_FP8_HEAD,),
    _RUNNER: (_FP8_HEAD,),
}

QWEN27B_PATCH_IDS = frozenset(_PATCH_PREFIX + module for module in _MODULE_FLAGS)


def enabled(*flags: str) -> bool:
    return any(os.environ.get(_PREFIX + flag) == "1" for flag in flags)


def _build_function(original, fingerprint: str, edits, target: str):
    """Apply checked, local source deltas without rewriting provider files."""
    if hasattr(original, "__wrapped__"):
        raise RuntimeError(f"{target}: expected the original Qwen 27B patch target")
    try:
        source = textwrap.dedent(inspect.getsource(original))
    except (OSError, TypeError) as exc:
        raise RuntimeError(f"{target}: cannot read the audited function source") from exc
    actual = hashlib.sha256(ast.dump(ast.parse(source)).encode()).hexdigest()
    if actual != fingerprint:
        raise RuntimeError(
            f"{target}: Qwen 27B optimization requires its audited source "
            f"(expected {fingerprint}, found {actual})"
        )

    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError(f"{target}: Qwen 27B patch anchor is ambiguous or absent")
        source = source.replace(before, after, 1)

    # Methods using zero-argument super() need the original __class__ cell.
    freevars = original.__code__.co_freevars
    if set(freevars) - {"__class__"}:
        raise RuntimeError(f"{target}: unexpected closure in Qwen 27B patch target")
    factory_source = (
        f"def _bind({', '.join(freevars)}):\n"
        + textwrap.indent(source, "    ")
        + f"    return {original.__name__}\n"
    )
    # Dynamo and inspect must see the patched source, including in spawned
    # workers. The file name denotes this process-local linecache entry.
    filename = f"{__file__}:{target}"
    namespace = {}
    flags = original.__code__.co_flags & __future__.annotations.compiler_flag
    code = compile(factory_source, filename, "exec", flags=flags, dont_inherit=True)
    exec(code, original.__globals__, namespace)
    replacement = namespace["_bind"](
        *(cell.cell_contents for cell in original.__closure__ or ())
    )
    replacement.__qualname__ = original.__qualname__
    if hasattr(replacement.__code__, "co_qualname"):
        replacement.__code__ = replacement.__code__.replace(
            co_qualname=original.__qualname__
        )
    linecache.cache[filename] = (
        len(factory_source), None, factory_source.splitlines(keepends=True), filename,
    )
    return replacement


def adapt_causal_conv1d(original):
    """Keep the tile change local to the Qwen GDN adapter."""
    module = "vllm.model_executor.layers.mamba.ops.causal_conv1d"
    name, fingerprint, edits = FUNCTION_DELTAS[module][0]
    return _build_function(original, fingerprint, edits, f"{module}.{name}")


def adapt_flash_attn_varlen(original):
    """Select the eager FP8 staging path from the plugin's backend only."""
    module = "flash_attn.flash_attn_interface"
    name, fingerprint, edits = FUNCTION_DELTAS[module][0]
    return _build_function(original, fingerprint, edits, f"{module}.{name}")


def _refresh_mtp_head(self) -> None:
    prepared = getattr(self, "_qwen27b_fp8_draft_head", None)
    if prepared is None:
        return
    import torch

    from vllm_hcu.ops.qwen27b_draft_head import requantize_weight_

    weight = self.model.lm_head.weight
    # Graphs own these existing buffers. Repack in place before resuming.
    requantize_weight_(weight, *prepared)
    torch.cuda.current_stream(weight.device).synchronize()


def _refresh_runner_head(self) -> None:
    refresh = getattr(self.speculator, "on_weights_updated", None)
    if refresh is not None:
        refresh()


def _with_reload_refresh(original):
    @functools.wraps(original)
    def reload_weights(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        self.on_weights_updated()
        return result

    return reload_weights


@functools.cache
def _callback(module_name: str):
    def apply(module: ModuleType) -> None:
        replacements = []
        for symbol, fingerprint, edits in FUNCTION_DELTAS.get(module_name, ()):
            owner = module
            if "." in symbol:
                owner_name, name = symbol.split(".", 1)
                owner = getattr(module, owner_name)
            else:
                name = symbol
            original = vars(owner)[name]
            replacement = _build_function(
                original, fingerprint, edits, f"{module_name}.{symbol}"
            )
            replacements.append((owner, name, replacement))

        if module_name == _MTP and enabled(_FP8_HEAD):
            replacements.append(
                (module.MTPSpeculator, "on_weights_updated", _refresh_mtp_head)
            )
        if module_name == _RUNNER:
            runner = module.GPUModelRunner
            replacements.extend((
                (runner, "reload_weights", _with_reload_refresh(runner.reload_weights)),
                (runner, "on_weights_updated", _refresh_runner_head),
            ))
        for owner, name, implementation in replacements:
            setattr(owner, name, implementation)

    return apply


def register_qwen27b_callbacks(
    coordinator: ExactImportCoordinator,
) -> list[ImportRegistration]:
    """Arm only enabled targets before the worker imports model code."""
    return [
        coordinator.register_callback(
            _PATCH_PREFIX + module,
            module,
            _callback(module),
            targets=tuple(
                f"{module}.{name}" for name, _, _ in FUNCTION_DELTAS.get(module, ())
            )
            or (f"{module}.GPUModelRunner.reload_weights",),
        )
        for module, flags in _MODULE_FLAGS.items()
        if enabled(*flags)
    ]
