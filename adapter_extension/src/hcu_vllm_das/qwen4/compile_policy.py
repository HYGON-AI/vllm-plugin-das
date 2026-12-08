# SPDX-License-Identifier: Apache-2.0
"""Publish Qwen4 plugin policy to vLLM's normal and AOT cache hashes."""
import os


def compile_policy():
    # Version the opaque custom-op ABI, including stable layer owner names.
    # Explicit tuning overrides also change model construction/forward binding.
    return (
        "qwen4-restored-fastpaths-single-request-gdn-v10",
        sorted((key, value) for key, value in os.environ.items()
               if key.startswith("HCU_QWEN4_") or key == "VLLM_GDN_DECODE_KERNEL"),
    )


def register_compile_policy():
    from vllm import envs
    name = "VLLM_HCU_QWEN4_COMPILE_POLICY"
    registry = envs.environment_variables
    existing = registry.get(name)
    if existing is not None and existing is not compile_policy:
        raise RuntimeError("Qwen4 compile policy already has another owner")
    registry[name] = compile_policy
