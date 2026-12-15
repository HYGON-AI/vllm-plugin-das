"""Bind scoped channel-FP8 provider policy to Core's compile-cache factors."""

import hashlib
from importlib import import_module, metadata
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError

from hcu_vllm_das.adapter_api import adapter_module

FACTOR = "VLLM_HCU_DEEPSEEK_V3_CHANNEL_FP8_POLICY"
_identity = None
_published = False
_failure = False
_disabled = None


def prepare():
    global _identity, _disabled, _failure
    if _failure:
        raise ExtensionCommitError("DeepSeek FP8 policy failed; restart the process")
    envs = import_module("vllm.envs")
    if envs.environment_variables.get(FACTOR) not in (None, compile_factor):
        raise RuntimeError("DeepSeek FP8 compile factor has another owner")
    disabled = adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe")
    if _disabled is not None and disabled != _disabled:
        _failure = True
        raise ExtensionCommitError("DeepSeek FP8 kill policy changed; restart the process")
    _disabled = disabled
    if _identity is None:
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256()
        for path in (
            root / "slimquant.py", Path(__file__),
            root / "quantization/deepseek_v3_fp8.py", root / "moe/aiter_fp8.py",
        ):
            digest.update(path.read_bytes())
        try:
            vendor = metadata.version("aiter")
        except metadata.PackageNotFoundError:
            vendor = "not-installed"
        _identity = "deepseek-v3-channel-fp8-v1:" + vendor + ":" + digest.hexdigest()


def publish():
    global _published
    prepare()
    import_module("vllm.envs").environment_variables[FACTOR] = compile_factor
    _published = True
    check_health()


def check_health():
    global _failure
    if (
        _failure or not _published
        or adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe") != _disabled
        or import_module("vllm.envs").environment_variables.get(FACTOR) is not compile_factor
    ):
        _failure = True
        raise ExtensionCommitError("DeepSeek FP8 compile policy changed; restart the process")


def compile_factor():
    check_health()
    return _identity, _disabled
