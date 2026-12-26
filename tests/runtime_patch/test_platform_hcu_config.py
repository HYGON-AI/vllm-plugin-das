# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Configuration contracts for maintained HCU runtime paths."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import inspect
import json
import math
import multiprocessing
import os
import pickle
import re
import subprocess
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

import vllm_hcu.patch.config as hcu_config_module
from vllm.config.vllm import VllmConfig
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm_hcu.model_executor.layers.quantization import slimquant_facade
from vllm_hcu.patch.config import HcuFeatureConfig, get_hcu_config, set_hcu_config
from vllm_hcu.patch.platform.core_fix import (
    patch_compilation_config,
    patch_engine_args,
    patch_hcu_config,
    patch_slimquant_registry,
    patch_vllm_config,
)
from vllm_hcu.patch.platform.core_fix._common import PatchCompatibilityError


REPO = Path(__file__).resolve().parents[2]
TARGET_VLLM_ROOT = Path(
    os.environ.get(
        "VLLM_HCU_TARGET_ROOT",
        Path(sys.modules["vllm"].__file__).resolve().parents[1],
    )
).resolve()
if not (TARGET_VLLM_ROOT / "vllm" / "__init__.py").is_file():
    raise RuntimeError(
        f"VLLM_HCU_TARGET_ROOT does not contain vllm: {TARGET_VLLM_ROOT}"
    )

_TARGET_SOURCE_ASSERTION = r'''
import os as _vllm_hcu_os
from pathlib import Path as _VllmHcuPath
import vllm as _vllm_hcu_target
_vllm_hcu_root = _VllmHcuPath(
    _vllm_hcu_os.environ["VLLM_HCU_TARGET_ROOT"]
).resolve()
_vllm_hcu_file = _VllmHcuPath(_vllm_hcu_target.__file__).resolve()
assert _vllm_hcu_file.is_relative_to(_vllm_hcu_root), (
    f"vllm resolved outside target root: {_vllm_hcu_file} not under {_vllm_hcu_root}"
)
'''


def test_hcu_accepts_gptq_alias_selected_by_current_vllm() -> None:
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm_hcu.platforms.hcu import HCUPlatform

    gptq_config = {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "desc_act": False,
        "sym": True,
    }
    resolved = get_quantization_config("gptq").override_quantization_method(
        gptq_config,
        user_quant=None,
    )

    assert resolved == "auto_gptq"
    HCUPlatform.verify_quantization(resolved)


def test_hcu_accepts_awq_alias_selected_by_current_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm_hcu.platforms.hcu import HCUPlatform

    monkeypatch.delenv("VLLM_USE_TRITON_AWQ", raising=False)
    awq_config = {
        "quant_method": "awq",
        "bits": 4,
        "group_size": 128,
        "zero_point": True,
    }
    resolved = get_quantization_config("awq").override_quantization_method(
        awq_config,
        user_quant=None,
    )

    assert resolved == "auto_awq"
    HCUPlatform.verify_quantization(resolved)
    assert os.environ.get("VLLM_USE_TRITON_AWQ") == "1"


@pytest.mark.parametrize(("num_tokens", "expected"), ((1, 3.0), (256, 128.0)))
def test_hcu_auto_awq_dense_linear_uses_triton_when_lightop_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    expected: float,
) -> None:
    import vllm.model_executor.parameter as parameter
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization import awq_triton
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQConfig,
        AutoAWQLinearMethod,
    )
    from vllm_hcu.platforms.hcu import HCUPlatform

    monkeypatch.delenv("VLLM_USE_TRITON_AWQ", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_AWQ", "0")
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter, "get_tensor_model_parallel_world_size", lambda: 1
    )

    def triton_gemm(input, qweight, scales, qzeros, split_k_iters):
        return torch.full(
            (input.shape[0], qweight.shape[1] * 8),
            3.0,
            dtype=input.dtype,
            device=input.device,
        )

    def triton_dequantize(qweight, scales, qzeros):
        return torch.ones(
            (qweight.shape[0], qweight.shape[1] * 8),
            dtype=scales.dtype,
            device=scales.device,
        )

    monkeypatch.setattr(awq_triton, "awq_gemm_triton", triton_gemm)
    monkeypatch.setattr(awq_triton, "awq_dequantize_triton", triton_dequantize)

    HCUPlatform.verify_quantization("auto_awq")
    assert os.environ.get("VLLM_USE_TRITON_AWQ") == "1"

    config = AutoAWQConfig(4, 128, True, False)
    layer = ReplicatedLinear(
        128,
        8,
        bias=False,
        params_dtype=torch.float16,
        quant_config=config,
        return_bias=False,
        disable_tp=True,
    )
    assert isinstance(layer.quant_method, AutoAWQLinearMethod)

    inputs = torch.ones((num_tokens, 128), dtype=torch.float16)
    output = layer(inputs)

    torch.testing.assert_close(
        output,
        torch.full_like(output, expected),
        rtol=0,
        atol=0,
    )


def _run_fresh_target(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    for name in (
        "VLLM_DP_RANK",
        "VLLM_DP_RANK_LOCAL",
        "VLLM_DP_SIZE",
        "VLLM_DP_MASTER_IP",
        "VLLM_DP_MASTER_PORT",
    ):
        env.pop(name, None)
    env["VLLM_PLUGINS"] = "__disabled__"
    env["VLLM_HCU_TARGET_ROOT"] = str(TARGET_VLLM_ROOT)
    env["PYTHONPATH"] = os.pathsep.join((str(REPO), str(TARGET_VLLM_ROOT)))
    return subprocess.run(
        [sys.executable, "-c", _TARGET_SOURCE_ASSERTION + code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


@pytest.mark.parametrize(
    "model_type", ["kimi_k3", "kimi_linear", "deepseek_v4", "qwen3", None]
)
@pytest.mark.parametrize("compiled", [False, True])
def test_ir_priority_scopes_kimi_fallback_to_its_model_config(model_type, compiled):
    from vllm.config.compilation import CompilationMode
    from vllm.platforms.interface import Platform
    from vllm_hcu.platforms.hcu import HCUPlatform

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type)
        ),
        compilation_config=SimpleNamespace(
            backend="inductor",
            mode=CompilationMode.VLLM_COMPILE if compiled else CompilationMode.NONE,
        ),
    )
    priority = dataclasses.asdict(HCUPlatform.get_default_ir_op_priority(config))
    if model_type in ("kimi_k3", "kimi_linear"):
        assert priority == {
            "rms_norm": ["vllm_c", "native"],
            "fused_add_rms_norm": ["vllm_c", "native"],
        }
    else:
        assert priority == dataclasses.asdict(
            Platform.get_default_ir_op_priority(config)
        )
        assert all(providers == ["native"] for providers in priority.values())


@pytest.mark.parametrize("model_config", [None, SimpleNamespace(hf_config=None)])
def test_ir_priority_without_model_metadata_preserves_platform_default(model_config):
    from vllm.platforms.interface import Platform
    from vllm_hcu.platforms.hcu import HCUPlatform

    config = SimpleNamespace(model_config=model_config)
    assert HCUPlatform.get_default_ir_op_priority(config) == (
        Platform.get_default_ir_op_priority(config)
    )


@dataclass
class _KernelConfig:
    moe_backend: str = "auto"


def _make_arg_utils_module() -> ModuleType:
    module = ModuleType(patch_engine_args.TARGET_MODULE)

    @dataclass
    class EngineArgs:
        additional_config: dict[str, Any] = field(default_factory=dict)
        attention_backend: str | None = None
        attention_config: dict[str, Any] = field(default_factory=dict)
        all2all_backend: str = "allgather_reducescatter"
        gdn_prefill_backend: str | None = None
        moe_backend: str = "auto"
        kernel_config: _KernelConfig | dict[str, Any] = field(
            default_factory=_KernelConfig
        )
        eplb_config: dict[str, Any] = field(default_factory=dict)
        speculative_config: dict[str, Any] | None = None

        def __post_init__(self) -> None:
            if isinstance(self.kernel_config, dict):
                self.kernel_config = _KernelConfig(**self.kernel_config)

        def create_engine_config(
            self,
            usage_context: object | None = None,
            headless: bool = False,
        ) -> object:
            del usage_context, headless
            kernel_config = copy.deepcopy(self.kernel_config)
            if self.moe_backend != "auto":
                kernel_config.moe_backend = self.moe_backend
            additional_config = copy.deepcopy(self.additional_config)
            if self.gdn_prefill_backend is not None:
                additional_config["gdn_prefill_backend"] = (
                    self.gdn_prefill_backend
                )
            return SimpleNamespace(
                additional_config=additional_config,
                kernel_config=kernel_config,
                parallel_config=SimpleNamespace(
                    all2all_backend=self.all2all_backend
                ),
            )

        @staticmethod
        def add_cli_args(parser: argparse.ArgumentParser):
            def parse_official_eplb(value: str) -> dict[str, Any]:
                payload = json.loads(value)
                unexpected = set(payload) & patch_engine_args._HCU_EPLB_FIELDS.keys()
                if unexpected:
                    raise ValueError(f"unexpected EPLB fields: {sorted(unexpected)}")
                return payload

            parser.add_argument(
                "--all2all-backend",
                choices=("allgather_reducescatter", "deepep_low_latency"),
                default="allgather_reducescatter",
            )
            parser.add_argument(
                "--gdn-prefill-backend",
                dest="gdn_prefill_backend",
                choices=["flashinfer", "triton", "cutedsl"],
                default=None,
            )
            parser.add_argument(
                "--eplb-config",
                type=parse_official_eplb,
                default={},
            )
            return parser

        @classmethod
        def from_cli_args(cls, args: argparse.Namespace):
            attrs = [item.name for item in dataclasses.fields(cls)]
            return cls(
                **{
                    name: getattr(args, name)
                    for name in attrs
                    if hasattr(args, name)
                }
            )

    @dataclass
    class AsyncEngineArgs(EngineArgs):
        enable_log_requests: bool = False

    module.EngineArgs = EngineArgs
    module.AsyncEngineArgs = AsyncEngineArgs
    return module


def test_hcu_platform_supports_multiple_kv_caches_per_layer_index() -> None:
    from vllm_hcu.platforms.hcu import HCUPlatform

    assert HCUPlatform.check_runner_kv_caches_multi_layer() is None


def test_engine_args_legacy_keywords_are_removed_before_official_init() -> None:
    module = _make_arg_utils_module()
    original_signature = inspect.signature(module.EngineArgs.__init__)
    assert patch_engine_args.apply_to_module(module)

    args = module.EngineArgs(
        enable_lightly_cp=True,
        enable_lightly_cplb=True,
        enable_custom_sp=True,
        enable_multi_layers_mtp=True,
        moe_backend="deep_gemm",
    )
    assert args.moe_backend == "deep_gemm"
    assert args.kernel_config.moe_backend == "auto"
    assert get_hcu_config(args) == HcuFeatureConfig(
        enable_lightly_cp=True,
        enable_lightly_cplb=True,
        enable_custom_sp=True,
        enable_multi_layers_mtp=True,
        moe_backend="deep_gemm",
    )
    assert inspect.signature(module.EngineArgs.__init__) == original_signature
    assert {item.name for item in fields(module.EngineArgs)} == {
        "additional_config",
        "attention_backend",
        "attention_config",
        "all2all_backend",
        "gdn_prefill_backend",
        "moe_backend",
        "kernel_config",
        "eplb_config",
        "speculative_config",
    }

    config = args.create_engine_config()
    assert config.kernel_config.moe_backend == "deep_gemm"
    assert get_hcu_config(config) == get_hcu_config(args)


def test_engine_args_normalizes_deepep_auto_and_extends_cli_choice() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    args = module.EngineArgs(all2all_backend="deepep_auto")
    assert args.all2all_backend == "deepep_low_latency"
    assert get_hcu_config(args).deepep_auto is True
    config = args.create_engine_config()
    assert config.parallel_config.all2all_backend == "deepep_low_latency"
    assert get_hcu_config(config).deepep_auto is True

    parser = module.EngineArgs.add_cli_args(argparse.ArgumentParser())
    parsed = parser.parse_args(["--all2all-backend", "deepep_auto"])
    assert parsed.all2all_backend == "deepep_auto"


@pytest.mark.parametrize("backend", ["hcu-boltops", "hcu-aiter"])
def test_engine_args_moves_hcu_gdn_prefill_backend_to_sidecar(
    backend: str,
) -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    args = module.EngineArgs(gdn_prefill_backend=backend)
    assert args.gdn_prefill_backend == "triton"
    assert get_hcu_config(args).hcu_gdn_prefill_backend == backend
    config = args.create_engine_config()
    assert config.additional_config["gdn_prefill_backend"] == "triton"
    assert get_hcu_config(config).hcu_gdn_prefill_backend == backend

    parser = module.EngineArgs.add_cli_args(argparse.ArgumentParser())
    parsed = parser.parse_args(["--gdn-prefill-backend", backend])
    cli_args = module.EngineArgs.from_cli_args(parsed)
    assert cli_args.gdn_prefill_backend == "triton"
    assert get_hcu_config(cli_args).hcu_gdn_prefill_backend == backend


@pytest.mark.parametrize("backend", [None, "triton", "flashinfer"])
def test_engine_args_keeps_official_gdn_prefill_backend(
    backend: str | None,
) -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    args = module.EngineArgs(gdn_prefill_backend=backend)
    assert args.gdn_prefill_backend == backend
    assert get_hcu_config(args).hcu_gdn_prefill_backend is None


@pytest.mark.parametrize("backend", ["hcu-boltops", "hcu-aiter"])
def test_engine_args_sidecar_only_gdn_prefill_backend_pins_triton(
    backend: str,
) -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    sidecar = {"hcu": {"hcu_gdn_prefill_backend": backend}}

    args = module.EngineArgs(additional_config=sidecar)
    assert args.gdn_prefill_backend == "triton"
    assert get_hcu_config(args).hcu_gdn_prefill_backend == backend

    # A reconstructed instance that bypassed the constructor normalisation.
    args.gdn_prefill_backend = None
    config = args.create_engine_config()
    assert args.gdn_prefill_backend == "triton"
    assert config.additional_config["gdn_prefill_backend"] == "triton"
    assert get_hcu_config(config).hcu_gdn_prefill_backend == backend


def test_engine_args_rejects_conflicting_gdn_prefill_backend() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    with pytest.raises(ValueError, match="conflicting hcu_gdn_prefill_backend"):
        module.EngineArgs(
            gdn_prefill_backend="hcu-aiter",
            additional_config={"hcu": {"hcu_gdn_prefill_backend": "hcu-boltops"}},
        )


@pytest.mark.parametrize("policy", ["locality_fair", "token_hash"])
def test_engine_args_extracts_nested_offline_eplb_fields(policy) -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    eplb_config = {
        "window_size": 512,
        "step_interval": 100,
        "expert_map_path": "/maps/hy4.json",
        "disable_rearrange": True,
        "static_dispatch_policy": policy,
    }

    args = module.EngineArgs(eplb_config=eplb_config)

    assert eplb_config["expert_map_path"] == "/maps/hy4.json"
    assert args.eplb_config == {"window_size": 512, "step_interval": 100}
    assert get_hcu_config(args) == HcuFeatureConfig(
        expert_map_path="/maps/hy4.json",
        eplb_disable_rearrange=True,
        eplb_static_dispatch_policy=policy,
    )

    config = args.create_engine_config()
    assert get_hcu_config(config) == get_hcu_config(args)
    assert config.parallel_config._vllm_hcu_expert_map_path == "/maps/hy4.json"
    assert config.parallel_config._vllm_hcu_expert_map_record_path is None
    assert config.parallel_config._vllm_hcu_eplb_disable_rearrange is True
    assert (
        config.parallel_config._vllm_hcu_eplb_static_dispatch_policy
        == policy
    )


@pytest.mark.parametrize("policy", ["hash", "tokenhash", "round_robin", ""])
def test_unknown_static_eplb_dispatch_policy_is_rejected(policy) -> None:
    with pytest.raises(ValueError, match="eplb_static_dispatch_policy"):
        HcuFeatureConfig(eplb_static_dispatch_policy=policy)


def test_engine_args_extracts_nested_offline_eplb_record_path() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    args = module.EngineArgs(
        eplb_config={"expert_map_record_path": "/maps/record.json"}
    )

    assert args.eplb_config == {}
    assert get_hcu_config(args).expert_map_record_path == "/maps/record.json"


def test_engine_args_cli_delays_offline_eplb_validation_until_hcu_init() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    parser = module.EngineArgs.add_cli_args(argparse.ArgumentParser())

    namespace = parser.parse_args(
        [
            "--eplb-config",
            json.dumps(
                {
                    "window_size": 16,
                    "step_interval": 16,
                    "num_redundant_experts": 8,
                    "use_async": False,
                    "expert_map_record_path": "/maps/hy4.json",
                }
            ),
        ]
    )
    args = module.EngineArgs.from_cli_args(namespace)

    assert args.eplb_config == {
        "window_size": 16,
        "step_interval": 16,
        "num_redundant_experts": 8,
        "use_async": False,
    }
    assert get_hcu_config(args).expert_map_record_path == "/maps/hy4.json"


def test_engine_args_rejects_conflicting_nested_offline_eplb_sidecar() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    with pytest.raises(ValueError, match="conflicting expert_map_path"):
        module.EngineArgs(
            additional_config={
                "hcu": HcuFeatureConfig(
                    expert_map_path="/maps/sidecar.json"
                ).to_dict()
            },
            eplb_config={"expert_map_path": "/maps/nested.json"},
        )


def test_dspark_deepep_auto_uses_standard_engine_args_path() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    speculative_config = {
        "method": "dspark",
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
    }

    args = module.EngineArgs(
        all2all_backend="deepep_auto",
        speculative_config=speculative_config,
    )

    assert args.all2all_backend == "deepep_low_latency"
    assert args.speculative_config == speculative_config
    assert get_hcu_config(args).deepep_auto is True
    config = args.create_engine_config()
    assert config.parallel_config.all2all_backend == "deepep_low_latency"
    assert get_hcu_config(config).deepep_auto is True


def test_omitted_all2all_backend_keeps_official_default_for_dspark() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    args = module.EngineArgs(
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 7,
        }
    )

    assert args.all2all_backend == "allgather_reducescatter"
    assert get_hcu_config(args).deepep_auto is False


@pytest.mark.parametrize(
    ("alias", "mode"),
    [
        ("FLASH_ATTN_CLASSIC", "classic"),
        ("flash_attn_cutlass", "cutlass"),
        ("flash_attn_varlen", "varlen"),
    ],
)
def test_engine_args_normalizes_hcu_flash_attention_aliases(
    alias: str, mode: str
) -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    top_level = module.EngineArgs(attention_backend=alias)
    assert top_level.attention_backend == "FLASH_ATTN"
    assert get_hcu_config(top_level).hcu_flash_attn_mode == mode
    assert get_hcu_config(top_level.create_engine_config()).hcu_flash_attn_mode == mode

    nested = module.EngineArgs(attention_config={"backend": alias})
    assert nested.attention_config["backend"] == "FLASH_ATTN"
    assert get_hcu_config(nested).hcu_flash_attn_mode == mode


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({}, "varlen"),
        ({"VLLM_HCU_USE_FLASH_ATTN": "1"}, "classic"),
        ({"VLLM_HCU_USE_FLASH_ATTN_UNIFIED": "1"}, "cutlass"),
    ],
)
def test_plain_flash_attention_defers_submode_to_legacy_environment(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    expected: str,
) -> None:
    for name in (
        "VLLM_HCU_USE_FLASH_ATTN",
        "VLLM_HCU_USE_FLASH_ATTN_UNIFIED",
        "VLLM_HCU_USE_FLASH_ATTN_VARLEN",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    top_level = module.EngineArgs(attention_backend="FLASH_ATTN")
    assert top_level.attention_backend == "FLASH_ATTN"
    assert get_hcu_config(top_level).hcu_flash_attn_mode is None

    nested = module.EngineArgs(attention_config={"backend": "FLASH_ATTN"})
    assert nested.attention_config["backend"] == "FLASH_ATTN"
    assert get_hcu_config(nested).hcu_flash_attn_mode is None

    config = _validation_config(get_hcu_config(top_level.create_engine_config()))
    feature_config = patch_vllm_config.validate_and_update_hcu_config(config)
    assert feature_config.hcu_flash_attn_mode == expected


@pytest.mark.parametrize(
    "backend",
    ["TRITON_ATTN", "ROCM_AITER_FA", "TORCH_SDPA"],
)
def test_engine_args_preserves_non_hcu_flash_attention_backends(
    backend: str,
) -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    top_level = module.EngineArgs(attention_backend=backend)
    assert top_level.attention_backend == backend
    assert get_hcu_config(top_level).hcu_flash_attn_mode is None

    nested = module.EngineArgs(attention_config={"backend": backend})
    assert nested.attention_config["backend"] == backend
    assert get_hcu_config(nested).hcu_flash_attn_mode is None


def test_async_engine_args_and_nested_deep_gemm_use_same_sidecar() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    args = module.AsyncEngineArgs(
        kernel_config={"moe_backend": "deep_gemm"},
        enable_custom_sp=True,
    )
    assert args.kernel_config.moe_backend == "deep_gemm"
    assert get_hcu_config(args).moe_backend == "deep_gemm"
    assert get_hcu_config(args).enable_custom_sp is True


def test_engine_args_rejects_conflicting_official_moe_backends() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    with pytest.raises(ValueError, match="KernelConfig selects deep_gemm"):
        module.EngineArgs(
            moe_backend="triton",
            kernel_config={"moe_backend": "deep_gemm"},
        )
    with pytest.raises(ValueError, match="KernelConfig.moe_backend"):
        module.EngineArgs(
            moe_backend="deep_gemm",
            kernel_config={"moe_backend": "triton"},
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"moe_backend": "dpsk_deep_gemm"},
        {"kernel_config": {"moe_backend": "dpsk_deep_gemm"}},
    ],
)
def test_engine_args_normalizes_legacy_deep_gemm_backend_at_construction(
    kwargs: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        hcu_config_module,
        "_legacy_backend_warning_emitted",
        False,
        raising=False,
    )
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    with pytest.warns(FutureWarning, match="dpsk_deep_gemm.*deep_gemm"):
        module.EngineArgs(**kwargs)
    args = module.EngineArgs(**kwargs)
    assert (
        args.moe_backend == "deep_gemm"
        or args.kernel_config.moe_backend == "deep_gemm"
    )
    assert get_hcu_config(args).moe_backend == "deep_gemm"
    assert args.create_engine_config().kernel_config.moe_backend == "deep_gemm"


@pytest.mark.parametrize("location", ["top_level", "kernel_config"])
def test_engine_args_normalizes_legacy_deep_gemm_backend_on_existing_object(
    location: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        hcu_config_module,
        "_legacy_backend_warning_emitted",
        False,
        raising=False,
    )
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    args = module.EngineArgs()
    if location == "top_level":
        args.moe_backend = "dpsk_deep_gemm"
    else:
        args.kernel_config.moe_backend = "dpsk_deep_gemm"

    with pytest.warns(FutureWarning, match="dpsk_deep_gemm.*deep_gemm"):
        config = args.create_engine_config()
    assert (
        args.moe_backend == "deep_gemm"
        or args.kernel_config.moe_backend == "deep_gemm"
    )
    assert get_hcu_config(args).moe_backend == "deep_gemm"
    assert config.kernel_config.moe_backend == "deep_gemm"


def test_real_v0251_engine_args_normalizes_legacy_deep_gemm_backend(
    tmp_path: Path,
) -> None:
    from transformers import Qwen3Config

    # This CPU configuration contract needs metadata, not a Hub connection.
    model_path = tmp_path / "qwen3-config"
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=64,
    ).save_pretrained(model_path)
    result = _run_fresh_target(
        f"MODEL_PATH = {str(model_path)!r}\n" + r'''
import os
import json
import tempfile
from pathlib import Path
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
from vllm.engine import arg_utils
from vllm_hcu.patch.platform.core_fix import patch_engine_args

patch_engine_args.apply_to_module(arg_utils)
arg_utils.current_platform.device_type = "cpu"

for kwargs in (
    {"moe_backend": "dpsk_deep_gemm"},
    {"kernel_config": {"moe_backend": "dpsk_deep_gemm"}},
):
    args = arg_utils.EngineArgs(model=MODEL_PATH, skip_tokenizer_init=True, **kwargs)
    assert args.moe_backend == "deep_gemm" or args.kernel_config.moe_backend == "deep_gemm"
    assert args.create_engine_config().kernel_config.moe_backend == "deep_gemm"

args = arg_utils.EngineArgs(model=MODEL_PATH, skip_tokenizer_init=True)
args.moe_backend = "dpsk_deep_gemm"
assert args.create_engine_config().kernel_config.moe_backend == "deep_gemm"

print("legacy-backend-normalized")
'''
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "legacy-backend-normalized" in result.stdout


def test_nested_speculative_multi_mtp_is_extracted_before_official_config() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    args = module.EngineArgs(
        speculative_config={
            "method": "mtp",
            "enable_multi_layers_mtp": True,
        }
    )
    assert args.speculative_config == {"method": "mtp"}
    assert get_hcu_config(args).enable_multi_layers_mtp is True
    assert pickle.loads(pickle.dumps(args.additional_config)) == args.additional_config

    args.speculative_config = {"enable_multi_layers_mtp": False}
    with pytest.raises(ValueError, match="sidecar and speculative_config"):
        args.create_engine_config()

    with pytest.raises(ValueError, match="conflicting enable_multi_layers_mtp"):
        module.EngineArgs(
            enable_multi_layers_mtp=False,
            speculative_config={"enable_multi_layers_mtp": True},
        )
    with pytest.raises(ValueError, match="sidecar and speculative_config"):
        module.EngineArgs(
            additional_config={
                "hcu": HcuFeatureConfig(
                    enable_multi_layers_mtp=False
                ).to_dict()
            },
            speculative_config={"enable_multi_layers_mtp": True},
        )


def test_positional_additional_config_is_merged_not_overwritten() -> None:
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    original_additional = {
        "unrelated": {"keep": True},
        "hcu": HcuFeatureConfig(
            enable_lightly_cp=True,
            enable_custom_sp=True,
        ).to_dict(),
    }
    args = module.EngineArgs(original_additional, enable_lightly_cp=True)
    assert args.additional_config["unrelated"] == {"keep": True}
    assert get_hcu_config(args) == HcuFeatureConfig(
        enable_lightly_cp=True,
        enable_custom_sp=True,
    )


def test_engine_args_preserves_platform_resolved_compile_factors() -> None:
    module = _make_arg_utils_module()
    original_create = module.EngineArgs.create_engine_config

    def create_engine_config(
        self,
        usage_context: object | None = None,
        headless: bool = False,
    ) -> object:
        config = original_create(self, usage_context, headless)
        config.model_config = SimpleNamespace(architectures=["Glm5NextForCausalLM"])
        config.parallel_config.prefill_context_parallel_size = 2
        config.speculative_config = SimpleNamespace(method="mtp")
        set_hcu_config(
            config,
            get_hcu_config(config).with_updates(
                fused_qwen3_rms_rope=False,
                hcu_flash_attn_mode="varlen",
                glm53_kda_cp_head_shard=True,
                glm53_pcp_mtp_sync=True,
            ),
        )
        return config

    module.EngineArgs.create_engine_config = create_engine_config
    patch_engine_args.apply_to_module(module)

    config = module.EngineArgs().create_engine_config()

    assert get_hcu_config(config).fused_qwen3_rms_rope is False
    assert get_hcu_config(config).hcu_flash_attn_mode == "varlen"
    assert get_hcu_config(config).glm53_kda_cp_head_shard is True
    assert get_hcu_config(config).glm53_pcp_mtp_sync is True


def test_engine_args_rejects_incompatible_target_signature() -> None:
    module = ModuleType(patch_engine_args.TARGET_MODULE)

    class BadEngineArgs:
        def __init__(self, additional_config=None, moe_backend="auto") -> None:
            pass

    module.EngineArgs = BadEngineArgs
    module.AsyncEngineArgs = BadEngineArgs
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_engine_args.apply_to_module(module)


def test_cli_registration_preserves_official_deep_gemm_backend() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--moe-backend",
        choices=["auto", "triton", "deep_gemm"],
        default="auto",
    )
    patch_hcu_config.register_hcu_cli_args(parser)
    patch_hcu_config.register_hcu_cli_args(parser)

    parsed = vars(
        parser.parse_args(
            [
                "--enable-lightly-cp",
                "--enable-lightly-cplb",
                "--enable-custom-sp",
                "--moe-backend",
                "deep_gemm",
            ]
        )
    )
    assert sum(action.dest == "enable_lightly_cp" for action in parser._actions) == 1

    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)
    args = module.EngineArgs.from_cli_args(argparse.Namespace(**parsed))
    assert args.moe_backend == "deep_gemm"
    assert get_hcu_config(args).moe_backend == "deep_gemm"
    assert args.create_engine_config().kernel_config.moe_backend == "deep_gemm"


def test_cli_registration_accepts_legacy_deep_gemm_backend() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--moe-backend",
        choices=["auto", "triton", "deep_gemm"],
        default="auto",
    )
    patch_hcu_config.register_hcu_cli_args(parser)

    assert parser.parse_args(
        ["--moe-backend", "dpsk_deep_gemm"]
    ).moe_backend == "dpsk_deep_gemm"


def test_cli_registration_reports_conflicting_destination() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--moe-backend", choices=["auto"])
    parser.add_argument("--enable-lightly-cp", type=str)
    with pytest.raises(PatchCompatibilityError, match="incompatible semantics"):
        patch_hcu_config.register_hcu_cli_args(parser)


def test_cli_registration_requires_official_deep_gemm_choice() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--moe-backend", choices=["auto", "triton"])
    with pytest.raises(PatchCompatibilityError, match="official 'deep_gemm'"):
        patch_hcu_config.register_hcu_cli_args(parser)


def test_cli_omission_preserves_sidecar_and_explicit_flag_overrides() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--moe-backend", choices=["auto", "deep_gemm"], default="auto"
    )
    parser.add_argument("--additional-config", type=json.loads, default={})
    patch_hcu_config.register_hcu_cli_args(parser)
    module = _make_arg_utils_module()
    patch_engine_args.apply_to_module(module)

    sidecar_true = json.dumps(
        {"hcu": HcuFeatureConfig(enable_custom_sp=True).to_dict()}
    )
    omitted = module.EngineArgs.from_cli_args(
        parser.parse_args(["--additional-config", sidecar_true])
    )
    assert get_hcu_config(omitted).enable_custom_sp is True

    deep_gemm_sidecar = json.dumps(
        {"hcu": HcuFeatureConfig(moe_backend="deep_gemm").to_dict()}
    )
    restored = module.EngineArgs.from_cli_args(
        parser.parse_args(["--additional-config", deep_gemm_sidecar])
    )
    assert restored.moe_backend == "deep_gemm"
    assert restored.create_engine_config().kernel_config.moe_backend == "deep_gemm"

    sidecar_false = json.dumps({"hcu": HcuFeatureConfig().to_dict()})
    explicit = module.EngineArgs.from_cli_args(
        parser.parse_args(
            [
                "--additional-config",
                sidecar_false,
                "--enable-custom-sp",
            ]
        )
    )
    assert get_hcu_config(explicit).enable_custom_sp is True


def _make_compilation_module() -> ModuleType:
    module = ModuleType(patch_compilation_config.TARGET_MODULE)

    class _CUDAGraphMode:
        def __init__(self, *, full: bool = False, piecewise: bool = False) -> None:
            self.full = full
            self.piecewise = piecewise

        def has_full_cudagraphs(self) -> bool:
            return self.full

        def has_piecewise_cudagraphs(self) -> bool:
            return self.piecewise

    full = _CUDAGraphMode(full=True)
    piecewise = _CUDAGraphMode(piecewise=True)
    full_and_piecewise = _CUDAGraphMode(full=True, piecewise=True)
    full_decode_only = _CUDAGraphMode(full=True)
    none = _CUDAGraphMode()

    class CompilationConfig:
        def __init__(self) -> None:
            self.pass_config = SimpleNamespace(enable_sp=False)
            self.calls = 0
            self.sp_observed = False
            self.splitting_calls = 0
            self.splitting_ops = ["vllm::unified_mla_attention_with_output"]
            self.use_inductor_graph_partition = False
            self.cudagraph_mode = full_and_piecewise

        def adjust_cudagraph_sizes_for_spec_decode(
            self,
            uniform_decode_query_len: int,
            tensor_parallel_size: int,
        ) -> tuple[int, int]:
            self.calls += 1
            self.sp_observed = self.pass_config.enable_sp
            return uniform_decode_query_len, tensor_parallel_size

        def set_splitting_ops_for_v1(
            self,
            all2all_backend: str,
            data_parallel_size: int = 1,
        ) -> tuple[str, int]:
            self.splitting_calls += 1
            return all2all_backend, data_parallel_size

    module.CUDAGraphMode = SimpleNamespace(
        NONE=none,
        FULL=full,
        PIECEWISE=piecewise,
        FULL_AND_PIECEWISE=full_and_piecewise,
        FULL_DECODE_ONLY=full_decode_only,
    )
    module.CompilationConfig = CompilationConfig
    return module


def test_compilation_custom_sp_adapter_preserves_feature_off_path() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()

    assert config.adjust_cudagraph_sizes_for_spec_decode(4, 8) == (4, 8)
    assert config.calls == 1
    assert config.sp_observed is False
    assert config.pass_config.enable_sp is False

    vllm_config = SimpleNamespace(
        additional_config={
            "hcu": HcuFeatureConfig(enable_custom_sp=True).to_dict()
        },
        compilation_config=config,
    )
    patch_compilation_config.bind_hcu_config(vllm_config)
    assert config.adjust_cudagraph_sizes_for_spec_decode(4, 8) == (4, 8)
    assert config.calls == 2
    assert config.sp_observed is True
    assert config.pass_config.enable_sp is False


def test_compilation_adapter_splits_hcu_sparse_indexer_from_piecewise_graph() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()

    assert config.set_splitting_ops_for_v1("allgather_reducescatter", 8) == (
        "allgather_reducescatter",
        8,
    )
    assert config.splitting_calls == 1
    assert config.splitting_ops[-1:] == ["vllm::hcu_sparse_attn_indexer"]

    config.set_splitting_ops_for_v1("allgather_reducescatter", 8)
    assert config.splitting_ops.count("vllm::hcu_sparse_attn_indexer") == 1


def test_compilation_adapter_falls_back_to_decode_graph_for_dp_deepep_auto() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    vllm_config = SimpleNamespace(
        additional_config={"hcu": HcuFeatureConfig(deepep_auto=True).to_dict()},
        compilation_config=config,
    )
    patch_compilation_config.bind_hcu_config(vllm_config)

    config.set_splitting_ops_for_v1("deepep_low_latency", 8)

    assert config.cudagraph_mode is module.CUDAGraphMode.FULL_DECODE_ONLY
    assert not config.cudagraph_mode.has_piecewise_cudagraphs()


@pytest.mark.parametrize(
    ("configured_mode", "expected_mode"),
    [
        ("FULL", "FULL_DECODE_ONLY"),
        ("PIECEWISE", "NONE"),
    ],
)
def test_compilation_adapter_normalizes_explicit_dp_deepep_auto_graph_mode(
    configured_mode: str,
    expected_mode: str,
) -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.cudagraph_mode = getattr(module.CUDAGraphMode, configured_mode)
    vllm_config = SimpleNamespace(
        additional_config={"hcu": HcuFeatureConfig(deepep_auto=True).to_dict()},
        compilation_config=config,
    )
    patch_compilation_config.bind_hcu_config(vllm_config)

    config.set_splitting_ops_for_v1("deepep_low_latency", 8)

    assert config.cudagraph_mode is getattr(
        module.CUDAGraphMode, expected_mode
    )


@pytest.mark.parametrize(
    "configured_mode",
    ["FULL", "PIECEWISE", "FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"],
)
def test_compilation_adapter_forces_fixed_ht_deepep_auto_producer_to_eager(
    configured_mode: str,
) -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.cudagraph_mode = getattr(module.CUDAGraphMode, configured_mode)
    vllm_config = SimpleNamespace(
        additional_config={"hcu": HcuFeatureConfig(deepep_auto=True).to_dict()},
        compilation_config=config,
        model_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
        speculative_config=SimpleNamespace(method="dspark"),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnector",
            kv_role="kv_producer",
        ),
    )
    patch_compilation_config.bind_hcu_config(vllm_config)

    config.set_splitting_ops_for_v1("deepep_low_latency", 8)

    assert config.cudagraph_mode is module.CUDAGraphMode.NONE


def test_compilation_adapter_limits_fixed_ll_deepep_auto_consumer_to_decode_full(
) -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.cudagraph_mode = module.CUDAGraphMode.FULL
    vllm_config = SimpleNamespace(
        additional_config={"hcu": HcuFeatureConfig(deepep_auto=True).to_dict()},
        compilation_config=config,
        model_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
        speculative_config=SimpleNamespace(method="dspark"),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnector",
            kv_role="kv_consumer",
        ),
    )
    patch_compilation_config.bind_hcu_config(vllm_config)

    config.set_splitting_ops_for_v1("deepep_low_latency", 8)

    assert config.cudagraph_mode is module.CUDAGraphMode.FULL_DECODE_ONLY


def test_compilation_adapter_restores_fixed_ht_policy_from_mapping_config() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.cudagraph_mode = module.CUDAGraphMode.FULL_DECODE_ONLY
    serialized_vllm_config = {
        "additional_config": {
            "hcu": HcuFeatureConfig(deepep_auto=True).to_dict()
        },
        "compilation_config": config,
        "model_config": {"architectures": ["DeepseekV4ForCausalLM"]},
        "speculative_config": {"method": "dspark"},
        "kv_transfer_config": {
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_producer",
        },
        "parallel_config": {
            "data_parallel_size": 4,
            "prefill_context_parallel_size": 1,
            "decode_context_parallel_size": 1,
        },
    }
    patch_compilation_config.bind_hcu_config(serialized_vllm_config)

    # Worker rebind accepts the pickled dictionary form. Use the callback's
    # default DP argument to prove the bound nested topology was restored too.
    config.set_splitting_ops_for_v1("deepep_low_latency")

    assert config.cudagraph_mode is module.CUDAGraphMode.NONE


def test_compilation_adapter_keeps_piecewise_for_single_rank_deepep_auto() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    vllm_config = SimpleNamespace(
        additional_config={"hcu": HcuFeatureConfig(deepep_auto=True).to_dict()},
        compilation_config=config,
    )
    patch_compilation_config.bind_hcu_config(vllm_config)

    config.set_splitting_ops_for_v1("deepep_low_latency", 1)

    assert config.cudagraph_mode is module.CUDAGraphMode.FULL_AND_PIECEWISE


def test_compilation_adapter_keeps_explicit_none_for_dp_deepep_auto() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.cudagraph_mode = module.CUDAGraphMode.NONE
    vllm_config = SimpleNamespace(
        additional_config={"hcu": HcuFeatureConfig(deepep_auto=True).to_dict()},
        compilation_config=config,
    )
    patch_compilation_config.bind_hcu_config(vllm_config)

    config.set_splitting_ops_for_v1("deepep_low_latency", 8)

    assert config.cudagraph_mode is module.CUDAGraphMode.NONE


def test_compilation_adapter_keeps_unrelated_backend_graph_mode() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    configured_mode = config.cudagraph_mode

    config.set_splitting_ops_for_v1("allgather_reducescatter", 8)

    assert config.cudagraph_mode is configured_mode


def test_compilation_adapter_defers_to_inductor_unsafe_tags() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.use_inductor_graph_partition = True

    config.set_splitting_ops_for_v1("allgather_reducescatter")
    assert "vllm::hcu_sparse_attn_indexer" not in config.splitting_ops


def test_compilation_adapter_skips_non_piecewise_cudagraphs() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.cudagraph_mode.piecewise = False

    config.set_splitting_ops_for_v1("allgather_reducescatter")
    assert "vllm::hcu_sparse_attn_indexer" not in config.splitting_ops


def test_compilation_adapter_requires_finalized_splitting_ops_list() -> None:
    module = _make_compilation_module()
    patch_compilation_config.apply_to_module(module)
    config = module.CompilationConfig()
    config.splitting_ops = None

    with pytest.raises(PatchCompatibilityError, match="finalized as a list"):
        config.set_splitting_ops_for_v1("allgather_reducescatter")


def test_compilation_adapter_rejects_adjust_signature_drift() -> None:
    module = ModuleType(patch_compilation_config.TARGET_MODULE)

    class CompilationConfig:
        def adjust_cudagraph_sizes_for_spec_decode(self, query_len: int) -> None:
            pass

        def set_splitting_ops_for_v1(
            self,
            all2all_backend: str,
            data_parallel_size: int = 1,
        ) -> None:
            pass

    module.CompilationConfig = CompilationConfig
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_compilation_config.apply_to_module(module)


def test_compilation_adapter_rejects_splitting_signature_drift() -> None:
    module = ModuleType(patch_compilation_config.TARGET_MODULE)

    class CompilationConfig:
        def adjust_cudagraph_sizes_for_spec_decode(
            self,
            uniform_decode_query_len: int,
            tensor_parallel_size: int,
        ) -> None:
            pass

        def set_splitting_ops_for_v1(self, all2all_backend: str) -> None:
            pass

    module.CompilationConfig = CompilationConfig
    with pytest.raises(
        PatchCompatibilityError,
        match="set_splitting_ops_for_v1.*incompatible signature",
    ):
        patch_compilation_config.apply_to_module(module)


class _FakeHFConfig:
    def __init__(self, text: str) -> None:
        self.text = text

    def get_text_config(self) -> object:
        return SimpleNamespace(name=self.text)


class _FakeModelConfig:
    def __init__(self, hf_config: _FakeHFConfig, *, enforce_eager: bool = True) -> None:
        self.hf_config = hf_config
        self.hf_text_config = hf_config.get_text_config()
        self.model_arch_config = self.get_model_arch_config()
        self.enforce_eager = enforce_eager
        self.use_mla = False

    def get_model_arch_config(self) -> str:
        return self.hf_text_config.name

    def verify_with_parallel_config(self, parallel_config: object) -> object:
        return parallel_config


class _FakeCompilationConfig:
    def __init__(self, sizes: list[int] | None = None) -> None:
        self.cudagraph_capture_sizes = sizes
        self.max_cudagraph_capture_size = None
        self.compile_sizes: list[int | str] | None = [
            "cudagraph_capture_sizes",
            999,
        ]
        self.post_init_calls = 0

    def post_init_cudagraph_sizes(self) -> None:
        self.post_init_calls += 1
        computed: list[int] = []
        for value in self.compile_sizes or []:
            if value == "cudagraph_capture_sizes":
                computed.extend(self.cudagraph_capture_sizes or [])
            else:
                computed.append(value)  # type: ignore[arg-type]
        self.compile_sizes = computed


def _make_vllm_module() -> ModuleType:
    module = ModuleType(patch_vllm_config.TARGET_MODULE)

    class FakeVllmConfig:
        def _maybe_enable_breakable_cudagraph(self) -> bool:
            return False

        def __init__(self, sizes: list[int] | None = None) -> None:
            self.additional_config: dict[str, Any] = {}
            self.model_config = _FakeModelConfig(_FakeHFConfig("old"))
            self.compilation_config = _FakeCompilationConfig(sizes)
            self.scheduler_config = SimpleNamespace(max_num_batched_tokens=64)
            self.speculative_config = SimpleNamespace(num_speculative_tokens=3)

        def with_hf_config(
            self,
            hf_config: _FakeHFConfig,
            architectures: list[str] | None = None,
        ) -> "FakeVllmConfig":
            del architectures
            updated = copy.copy(self)
            updated.model_config = copy.copy(self.model_config)
            updated.model_config.hf_config = hf_config
            # This deliberately emulates the stale upstream order.
            updated.model_config.model_arch_config = (
                updated.model_config.get_model_arch_config()
            )
            return updated

        def _set_cudagraph_sizes(self) -> str:
            if self.compilation_config.cudagraph_capture_sizes is None:
                self.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8, 16, 64]
            self.compilation_config.max_cudagraph_capture_size = max(
                self.compilation_config.cudagraph_capture_sizes
            )
            self.compilation_config.post_init_cudagraph_sizes()
            return "upstream-result"

        def _get_v2_model_runner_unsupported_features(self) -> list[str]:
            return []

        def _validate_v2_model_runner(self) -> None:
            return None

    module.VllmConfig = FakeVllmConfig
    module.ModelConfig = _FakeModelConfig
    return module


def test_vllm_adapter_refreshes_hf_text_config_and_arch_config() -> None:
    module = _make_vllm_module()
    patch_vllm_config.apply_to_module(module)
    config = module.VllmConfig()
    updated = config.with_hf_config(_FakeHFConfig("new"))
    assert updated.model_config.hf_text_config.name == "new"
    assert updated.model_config.model_arch_config == "new"


def test_request_cudagraph_buckets_and_feature_off_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _make_vllm_module()
    patch_vllm_config.apply_to_module(module)

    monkeypatch.setattr(
        patch_vllm_config, "_request_cudagraph_buckets_enabled", lambda: False
    )
    feature_off = module.VllmConfig()
    assert feature_off._set_cudagraph_sizes() == "upstream-result"
    assert feature_off.compilation_config.cudagraph_capture_sizes == [
        1,
        2,
        4,
        8,
        16,
        64,
    ]
    assert feature_off.compilation_config.post_init_calls == 1

    monkeypatch.setattr(
        patch_vllm_config, "_request_cudagraph_buckets_enabled", lambda: True
    )
    enabled = module.VllmConfig()
    assert enabled._set_cudagraph_sizes() == "upstream-result"
    assert enabled.compilation_config.cudagraph_capture_sizes == [
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        40,
        48,
        56,
        64,
    ]
    assert enabled.compilation_config.compile_sizes == [
        *enabled.compilation_config.cudagraph_capture_sizes,
        999,
    ]
    assert enabled.compilation_config.post_init_calls == 2

    explicit = module.VllmConfig([2, 6])
    explicit._set_cudagraph_sizes()
    assert explicit.compilation_config.cudagraph_capture_sizes == [2, 6]
    assert explicit.compilation_config.post_init_calls == 1


def test_real_v0251_set_cudagraph_binds_custom_sp_before_first_adjustment() -> None:
    result = _run_fresh_target(
        "import json; from types import SimpleNamespace; "
        "import vllm.config.compilation as compilation_module; "
        "import vllm.config.vllm as vllm_module; "
        "from vllm.config.compilation import CUDAGraphMode,CompilationConfig; "
        "from vllm.v1.attention.backend import AttentionCGSupport; "
        "from vllm_hcu.patch.config import HcuFeatureConfig; "
        "from vllm_hcu.patch.platform.core_fix import ("
        "patch_compilation_config,patch_vllm_config); "
        "patch_compilation_config.apply(compilation_module); "
        "patch_vllm_config.apply(vllm_module); "
        "sizes=[1,2,3,4,5,6,7,8,9,10,12,16]; "
        "make=lambda enabled:object.__new__(vllm_module.VllmConfig); "
        "enabled=make(True); "
        "enabled.model_config=SimpleNamespace(enforce_eager=False); "
        "enabled.compilation_config=CompilationConfig(cudagraph_mode="
        "CUDAGraphMode.FULL,cudagraph_capture_sizes=list(sizes),"
        "max_cudagraph_capture_size=16); "
        "enabled.parallel_config=SimpleNamespace(tensor_parallel_size=4); "
        "enabled.scheduler_config=SimpleNamespace(max_num_seqs=8,"
        "max_num_batched_tokens=64); "
        "enabled.speculative_config=SimpleNamespace(num_speculative_tokens=1); "
        "enabled.performance_mode='balanced'; "
        "enabled.additional_config={'hcu':HcuFeatureConfig("
        "enable_custom_sp=True).to_dict()}; enabled._set_cudagraph_sizes(); "
        "initial_enabled=list(enabled.compilation_config.cudagraph_capture_sizes); "
        "enabled_mode=enabled.compilation_config."
        "resolve_cudagraph_mode_and_sizes(AttentionCGSupport.ALWAYS,None,"
        "uniform_decode_query_len=2,use_v2_model_runner=False,"
        "tensor_parallel_size=4); "
        "disabled=make(False); "
        "disabled.model_config=SimpleNamespace(enforce_eager=False); "
        "disabled.compilation_config=CompilationConfig(cudagraph_mode="
        "CUDAGraphMode.FULL,cudagraph_capture_sizes=list(sizes),"
        "max_cudagraph_capture_size=16); "
        "disabled.parallel_config=SimpleNamespace(tensor_parallel_size=4); "
        "disabled.scheduler_config=SimpleNamespace(max_num_seqs=8,"
        "max_num_batched_tokens=64); "
        "disabled.speculative_config=SimpleNamespace(num_speculative_tokens=1); "
        "disabled.performance_mode='balanced'; "
        "disabled.additional_config={'hcu':HcuFeatureConfig().to_dict()}; "
        "disabled._set_cudagraph_sizes(); "
        "initial_disabled=list(disabled.compilation_config.cudagraph_capture_sizes); "
        "disabled_mode=disabled.compilation_config."
        "resolve_cudagraph_mode_and_sizes(AttentionCGSupport.ALWAYS,None,"
        "uniform_decode_query_len=2,use_v2_model_runner=False,"
        "tensor_parallel_size=4); "
        "print(json.dumps({'initial_enabled':initial_enabled,"
        "'initial_disabled':initial_disabled,'enabled':enabled."
        "compilation_config.cudagraph_capture_sizes,'disabled':disabled."
        "compilation_config.cudagraph_capture_sizes,'enabled_sp_after':enabled."
        "compilation_config.pass_config.enable_sp,'disabled_sp_after':disabled."
        "compilation_config.pass_config.enable_sp,'enabled_mode':enabled_mode.name,"
        "'disabled_mode':disabled_mode.name}))"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "initial_enabled": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16],
        "initial_disabled": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16],
        "enabled": [4, 8, 12, 16],
        "disabled": [2, 4, 6, 8, 10, 12, 16],
        "enabled_sp_after": False,
        "disabled_sp_after": None,
        "enabled_mode": "FULL",
        "disabled_mode": "FULL",
    }


class _ValidationCompilation:
    def __init__(self) -> None:
        # Mirrors CompilationConfig: no attention layers are registered yet.
        self.custom_ops: list[str] = []
        self.static_forward_context: dict[str, object] = {}


def _validation_config(feature_config: HcuFeatureConfig) -> object:
    return SimpleNamespace(
        additional_config={"hcu": feature_config.to_dict()},
        compilation_config=_ValidationCompilation(),
        model_config=SimpleNamespace(
            architectures=["Qwen3ForCausalLM"],
            enforce_eager=True,
            use_mla=False,
            max_model_len=4096,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        speculative_config=None,
        kernel_config=SimpleNamespace(moe_backend=feature_config.moe_backend),
        kv_transfer_config=None,
    )


def test_explicit_aiter_stays_inside_official_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.config.compilation import CUDAGraphMode

    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    config = _validation_config(HcuFeatureConfig())
    config.model_config.enforce_eager = False
    config.kernel_config.moe_backend = "aiter"
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.compilation_config.use_inductor_graph_partition = True
    config.compilation_config.splitting_ops = ["existing::split"]

    patch_vllm_config.validate_and_update_hcu_config(config)

    assert (
        config.compilation_config.cudagraph_mode
        is CUDAGraphMode.FULL_AND_PIECEWISE
    )
    assert config.compilation_config.use_inductor_graph_partition is False
    assert config.compilation_config.splitting_ops == ["existing::split"]
    assert os.environ["VLLM_MOE_SKIP_PADDING"] == "0"


def test_triton_moe_preserves_official_cudagraph_mode() -> None:
    from vllm.config.compilation import CUDAGraphMode

    config = _validation_config(HcuFeatureConfig())
    config.kernel_config.moe_backend = "triton"
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config.compilation_config.use_inductor_graph_partition = True
    config.compilation_config.splitting_ops = []

    patch_vllm_config.validate_and_update_hcu_config(config)

    assert (
        config.compilation_config.cudagraph_mode
        is CUDAGraphMode.FULL_AND_PIECEWISE
    )
    assert config.compilation_config.use_inductor_graph_partition is True
    assert config.compilation_config.splitting_ops == []


def test_deepep_low_latency_defers_capacity_check_until_model_is_known() -> None:
    config = _validation_config(
        HcuFeatureConfig(moe_backend="deep_gemm")
    )
    config.parallel_config.all2all_backend = "deepep_low_latency"
    config.scheduler_config.max_num_batched_tokens = 512

    patch_vllm_config.validate_and_update_hcu_config(config)

    assert config.scheduler_config.max_num_batched_tokens == 512


def test_deepep_low_latency_capacity_does_not_truncate_long_prompts() -> None:
    config = _validation_config(
        HcuFeatureConfig(moe_backend="deep_gemm")
    )
    config.parallel_config.all2all_backend = "deepep_low_latency"

    patch_vllm_config.validate_and_update_hcu_config(config)

    # max_num_batched_tokens limits each chunked-prefill scheduler iteration;
    # it must not reduce the accepted model/prompt length.
    assert config.scheduler_config.max_num_batched_tokens == 256
    assert config.model_config.max_model_len == 4096


def test_deepep_high_throughput_keeps_larger_scheduler_capacity() -> None:
    config = _validation_config(
        HcuFeatureConfig(moe_backend="deep_gemm")
    )
    config.parallel_config.all2all_backend = "deepep_high_throughput"
    config.scheduler_config.max_num_batched_tokens = 512

    patch_vllm_config.validate_and_update_hcu_config(config)

    assert config.scheduler_config.max_num_batched_tokens == 512


def test_deepep_auto_rejects_eplb_before_model_loading() -> None:
    config = _validation_config(HcuFeatureConfig(deepep_auto=True))
    config.parallel_config.all2all_backend = "deepep_low_latency"
    config.parallel_config.enable_eplb = True

    with pytest.raises(
        ValueError,
        match="deepep_auto.*EPLB.*not supported",
    ):
        patch_vllm_config.validate_and_update_hcu_config(config)


def test_deepep_auto_accepts_static_eplb_without_rearrangement() -> None:
    config = _validation_config(
        HcuFeatureConfig(deepep_auto=True, expert_map_path="/tmp/map.json")
    )
    config.parallel_config.all2all_backend = "deepep_low_latency"
    config.parallel_config.enable_eplb = True
    config.parallel_config.data_parallel_size = 8
    config.parallel_config.enable_expert_parallel = True

    patch_vllm_config.validate_and_update_hcu_config(config)


@pytest.mark.parametrize(
    ("data_parallel_size", "enable_expert_parallel", "message"),
    [
        (1, True, "data_parallel_size > 1"),
        (8, False, "enable_expert_parallel=True"),
    ],
)
def test_deepep_auto_rejects_non_dp_ep_topology_before_model_loading(
    data_parallel_size: int,
    enable_expert_parallel: bool,
    message: str,
) -> None:
    config = _validation_config(HcuFeatureConfig(deepep_auto=True))
    config.parallel_config.all2all_backend = "deepep_low_latency"
    config.parallel_config.enable_eplb = False
    config.parallel_config.data_parallel_size = data_parallel_size
    config.parallel_config.enable_expert_parallel = enable_expert_parallel

    with pytest.raises(ValueError, match=message):
        patch_vllm_config.validate_and_update_hcu_config(config)


def test_deepseek_v4_dspark_draft_clone_reuses_target_deepep_topology() -> None:
    target_parallel = SimpleNamespace(
        all2all_backend="deepep_low_latency",
        tensor_parallel_size=4,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=False,
        use_ubatching=False,
    )
    draft_parallel = SimpleNamespace(
        all2all_backend="allgather_reducescatter",
        tensor_parallel_size=4,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )
    target_additional = {
        "hcu": HcuFeatureConfig(deepep_auto=True).to_dict(),
        "unrelated": {"keep": True},
    }
    config = _validation_config(HcuFeatureConfig())
    # vllm.config.replace() retains the target's additional_config object when
    # it swaps in SpeculativeConfig.draft_parallel_config for DSpark.
    config.additional_config = target_additional
    config.parallel_config = draft_parallel
    config.model_config.architectures = ["DeepseekV4ForCausalLM"]
    config.speculative_config = SimpleNamespace(
        method="dspark",
        target_parallel_config=target_parallel,
        draft_parallel_config=draft_parallel,
    )

    resolved = patch_vllm_config.validate_and_update_hcu_config(config)

    assert resolved.deepep_auto is True
    assert get_hcu_config(config).deepep_auto is True
    assert config.parallel_config is target_parallel
    assert target_parallel._vllm_hcu_deepep_auto is True
    assert not hasattr(draft_parallel, "_vllm_hcu_deepep_auto")
    assert config.additional_config is target_additional
    assert config.additional_config["unrelated"] == {"keep": True}
    assert get_hcu_config(target_additional).deepep_auto is True


def test_deepseek_v4_dspark_megamoe_reuses_target_dp_ep_topology() -> None:
    from vllm.config.speculative import SpeculativeConfig
    from vllm.config import ParallelConfig

    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=8,
        enable_expert_parallel=True,
    )
    draft_parallel = SpeculativeConfig.create_draft_parallel_config(
        target_parallel, speculative_draft_tensor_parallel_size=1
    )
    assert draft_parallel.data_parallel_size == 1
    assert draft_parallel.enable_expert_parallel is False

    config = _validation_config(HcuFeatureConfig())
    config.kernel_config.moe_backend = "deep_gemm_mega_moe"
    config.model_config.architectures = ["DeepseekV4ForCausalLM"]
    config.parallel_config = draft_parallel
    config.speculative_config = SimpleNamespace(
        method="dspark",
        target_parallel_config=target_parallel,
        draft_parallel_config=draft_parallel,
    )

    patch_vllm_config.validate_and_update_hcu_config(config)

    assert config.parallel_config is target_parallel
    assert config.parallel_config.data_parallel_size == 8
    assert config.parallel_config.enable_expert_parallel is True


def test_deepseek_v4_dspark_deepep_rejects_mismatched_draft_tp() -> None:
    target_parallel = SimpleNamespace(
        all2all_backend="deepep_low_latency",
        tensor_parallel_size=4,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=False,
        use_ubatching=False,
    )
    draft_parallel = SimpleNamespace(
        all2all_backend="allgather_reducescatter",
        tensor_parallel_size=2,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )
    config = _validation_config(HcuFeatureConfig(deepep_auto=True))
    config.model_config.architectures = ["DeepseekV4ForCausalLM"]
    config.parallel_config = draft_parallel
    config.speculative_config = SimpleNamespace(
        method="dspark",
        target_parallel_config=target_parallel,
        draft_parallel_config=draft_parallel,
    )

    with pytest.raises(ValueError, match="draft_tp=2, target_tp=4"):
        patch_vllm_config.validate_and_update_hcu_config(config)


def test_deepep_auto_rejects_ubatching_before_model_loading() -> None:
    config = _validation_config(HcuFeatureConfig(deepep_auto=True))
    config.parallel_config.all2all_backend = "deepep_low_latency"
    config.parallel_config.data_parallel_size = 8
    config.parallel_config.enable_expert_parallel = True
    config.parallel_config.use_ubatching = True

    with pytest.raises(
        ValueError,
        match="deepep_auto.*ubatching.*not supported",
    ):
        patch_vllm_config.validate_and_update_hcu_config(config)


def _dspark_pd_config(
    connector: str,
    architecture: str = "DeepseekV4ForCausalLM",
) -> object:
    config = _validation_config(HcuFeatureConfig())
    config.model_config.architectures = [architecture]
    config.speculative_config = SimpleNamespace(method="dspark")
    config.kv_transfer_config = SimpleNamespace(kv_connector=connector)
    return config


def test_deepseek_v4_dspark_allows_mooncake_pd_before_model_loading() -> None:
    patch_vllm_config.validate_and_update_hcu_config(
        _dspark_pd_config("MooncakeConnector")
    )


def test_deepseek_v4_enables_breakable_cuda_graph_by_default() -> None:
    variable = "VLLM_USE_BREAKABLE_CUDAGRAPH"
    original = os.environ.get(variable)
    with pytest.MonkeyPatch.context() as environment:
        # Seed then delete so MonkeyPatch records how to restore an initially
        # absent variable after the code under test writes it directly.
        environment.setenv(variable, "test-restore-sentinel")
        environment.delenv(variable)
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["DeepseekV4ForCausalLM"],
                enforce_eager=False,
            )
        )

        patch_vllm_config._normalize_hcu_breakable_cudagraph(config)

        assert os.environ[variable] == "1"
    assert os.environ.get(variable) == original


@pytest.mark.parametrize("connector", ["NixlConnector", "ExampleConnector"])
def test_deepseek_v4_dspark_rejects_unvalidated_pd_connectors(
    connector: str,
) -> None:
    with pytest.raises(ValueError, match=f"DSpark.*{connector}"):
        patch_vllm_config.validate_and_update_hcu_config(
            _dspark_pd_config(connector)
        )


def test_non_deepseek_dspark_does_not_gain_mooncake_pd_support() -> None:
    with pytest.raises(ValueError, match="DeepSeek-V4"):
        patch_vllm_config.validate_and_update_hcu_config(
            _dspark_pd_config("MooncakeConnector", "Qwen3ForCausalLM")
        )


@pytest.fixture
def qwen3_vl_defaults(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)


@pytest.mark.usefixtures("qwen3_vl_defaults")
def test_hcu_config_validation_binds_sidecar_without_upstream_fields() -> None:
    feature_config = HcuFeatureConfig(
        enable_lightly_cp=True,
        enable_lightly_cplb=True,
        enable_custom_sp=True,
        enable_multi_layers_mtp=True,
        moe_backend="deep_gemm",
        hcu_flash_attn_mode="cutlass",
    )
    config = _validation_config(feature_config)
    assert patch_vllm_config.validate_and_update_hcu_config(config) == (
        feature_config.with_updates(
            vision_rope=False, vision_bias=False, qwen3_vl_mlp=False,
            glm53_kda_cp_head_shard=False, glm53_pcp_mtp_sync=False,
        )
    )
    # CompilationConfig has no duplicate serialized sidecar; the process-local
    # binding is derived again from authoritative additional_config after IPC.
    assert "_vllm_hcu_feature_config" not in vars(config.compilation_config)
    assert config.kernel_config.moe_backend == "deep_gemm"
    assert not hasattr(config.parallel_config, "enable_lightly_cp")

    config.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="only supports eager"):
        patch_vllm_config.validate_and_update_hcu_config(config)
    config.model_config.enforce_eager = True
    config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP"):
        patch_vllm_config.validate_and_update_hcu_config(config)


@pytest.mark.parametrize("flash_attn_mode", ["cutlass", "varlen"])
@pytest.mark.usefixtures("qwen3_vl_defaults")
def test_compilation_binding_is_recreated_after_pickle(
    flash_attn_mode: str,
) -> None:
    feature_config = HcuFeatureConfig(
        enable_custom_sp=True,
        hcu_flash_attn_mode=flash_attn_mode,
    )
    config = _validation_config(feature_config)
    patch_vllm_config.validate_and_update_hcu_config(config)
    restored = pickle.loads(pickle.dumps(config))
    assert "_vllm_hcu_feature_config" not in vars(restored.compilation_config)
    expected = feature_config.with_updates(
        vision_rope=False, vision_bias=False, qwen3_vl_mlp=False,
        glm53_kda_cp_head_shard=False, glm53_pcp_mtp_sync=False,
    )
    assert get_hcu_config(restored) == expected
    assert patch_vllm_config.validate_and_update_hcu_config(restored) == expected


def _make_quantization_module() -> ModuleType:
    module = ModuleType(patch_slimquant_registry.TARGET_MODULE)
    module.QUANTIZATION_METHODS = []
    module._CUSTOMIZED_METHOD_TO_QUANT_CONFIG = {}

    def register(name: str):
        def decorator(config_cls: type[QuantizationConfig]):
            module.QUANTIZATION_METHODS.append(name)
            module._CUSTOMIZED_METHOD_TO_QUANT_CONFIG[name] = config_cls
            return config_cls

        return decorator

    module.register_quantization_config = register
    return module


def test_slimquant_uses_public_registry_without_loading_concrete_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _make_quantization_module()

    def forbidden_import(name: str) -> ModuleType:
        raise AssertionError(f"concrete import during registration: {name}")

    monkeypatch.setattr(slimquant_facade.importlib, "import_module", forbidden_import)
    assert patch_slimquant_registry.apply_to_module(module)
    assert module.QUANTIZATION_METHODS == [
        "slimquant_marlin",
        "slimquant_compressed_tensors_marlin",
        "slimquant_w4a8",
    ]
    assert not patch_slimquant_registry.apply_to_module(module)

    facade = module._CUSTOMIZED_METHOD_TO_QUANT_CONFIG["slimquant_w4a8"]
    assert (
        facade.override_quantization_method(
            {"quant_method": "slimquant_w4a8"}, None, hf_config=object()
        )
        == "slimquant_w4a8"
    )
    with pytest.raises(AssertionError, match="concrete import"):
        facade.get_supported_act_dtypes()


def test_slimquant_marlin_facade_resolves_supported_activation_dtypes() -> None:
    assert slimquant_facade.SlimQuantMarlinFacade.get_supported_act_dtypes() == [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ]


def test_slimquant_registry_rejects_provider_conflict() -> None:
    module = _make_quantization_module()
    module.QUANTIZATION_METHODS.append("slimquant_w4a8")
    module._CUSTOMIZED_METHOD_TO_QUANT_CONFIG["slimquant_w4a8"] = object
    with pytest.raises(PatchCompatibilityError, match="already registered"):
        patch_slimquant_registry.apply_to_module(module)


def test_slimquant_marlin_inherits_v0251_compressed_tensors_constructor() -> None:
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm_hcu.model_executor.layers.quantization.compressed_tensors.compressed_tensors_marlin import (
        SlimQuantCompressedTensorsMarlinConfig,
    )

    assert inspect.signature(
        SlimQuantCompressedTensorsMarlinConfig.__init__
    ) == inspect.signature(CompressedTensorsConfig.__init__)
    config = SlimQuantCompressedTensorsMarlinConfig.from_config(
        {
            "config_groups": {},
            "format": "int-quantized",
            "ignore": [],
            "kv_cache_scheme": None,
            "quant_method": "compressed-tensors",
        }
    )
    assert config.target_scheme_map == {}
    assert config.ignore == []
    assert config.quant_format == "int-quantized"

    # v0.25.1's FusedMoE public symbol is a factory and may be wrapped by HCU;
    # quantization dispatch must use the target-owned RoutedExperts type.
    source = (REPO / Path(
        "vllm_hcu/model_executor/layers/quantization/compressed_tensors/"
        "compressed_tensors_marlin.py"
    )).read_text(encoding="utf-8-sig")
    assert "isinstance(layer, RoutedExperts)" in source
    assert "isinstance(layer, FusedMoE)" not in source
    assert config.get_quant_method(torch.nn.Embedding(4, 4), "embed") is None

    from vllm_hcu.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe_marlin import (
        CompressedTensorsW8A8FP8MarlinMoEMethod,
        CompressedTensorsW8A8Int8MarlinMoEMethod,
    )

    target_prefix = (
        "self",
        "layer",
        "x",
        "topk_weights",
        "topk_ids",
        "shared_experts",
        "shared_experts_input",
    )
    for method in (
        CompressedTensorsW8A8FP8MarlinMoEMethod.apply,
        CompressedTensorsW8A8Int8MarlinMoEMethod.apply,
    ):
        parameters = tuple(inspect.signature(method).parameters)
        assert parameters[: len(target_prefix)] == target_prefix
        assert parameters[len(target_prefix) :] == ("i_q", "i_s")


@pytest.mark.hcu
def test_slimquant_fp8_moe_repack_preserves_fp8_without_widening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_hcu.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors_moe_marlin as moe_marlin,
    )

    method = object.__new__(
        moe_marlin.CompressedTensorsW8A8FP8MarlinMoEMethod
    )
    method.use_deepep = False

    def fp8_parameter(shape: tuple[int, ...]) -> torch.nn.Parameter:
        values = torch.linspace(-1.0, 1.0, math.prod(shape)).reshape(shape)
        return torch.nn.Parameter(
            values.to(torch.float8_e4m3fn), requires_grad=False
        )

    layer = SimpleNamespace(
        w13_weight=fp8_parameter((2, 128, 64)),
        w2_weight=fp8_parameter((2, 64, 64)),
    )
    expected_w13 = torch.stack(
        [
            moe_marlin.get_w8a8_int8_marlin_weights(weight)
            for weight in layer.w13_weight
        ]
    )
    expected_w2 = torch.stack(
        [
            moe_marlin.get_w8a8_int8_marlin_weights(weight)
            for weight in layer.w2_weight
        ]
    )

    def reject_widening(_tensor: torch.Tensor) -> torch.Tensor:
        raise AssertionError("FP8 checkpoint weights must not widen through FP32")

    def reject_per_expert_stack(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise AssertionError("FP8 MoE weights must be repacked as a full tensor")

    monkeypatch.setattr(
        moe_marlin, "fp32_to_fp8_e4m3fn", reject_widening
    )
    monkeypatch.setattr(torch, "stack", reject_per_expert_stack)

    method.process_weights_after_loading(layer)

    assert layer.w13_weight.dtype == torch.float8_e4m3fn
    assert layer.w2_weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(layer.w13_weight.float(), expected_w13.float())
    torch.testing.assert_close(layer.w2_weight.float(), expected_w2.float())


def test_slimquant_marlin_repack_supports_full_expert_tensor() -> None:
    from vllm_hcu.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors_moe_marlin as moe_marlin,
    )

    weight = torch.arange(16, dtype=torch.int8).reshape(2, 2, 4)

    actual = moe_marlin.get_w8a8_int8_marlin_weights(weight, k_tile=2)

    expected = torch.tensor(
        [
            [[0, 1, 4, 5], [2, 3, 6, 7]],
            [[8, 9, 12, 13], [10, 11, 14, 15]],
        ],
        dtype=torch.int8,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("shape", [(4,), (1, 2, 3, 4)])
def test_slimquant_marlin_repack_rejects_non_matrix_weights(
    shape: tuple[int, ...],
) -> None:
    from vllm_hcu.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors_moe_marlin as moe_marlin,
    )

    with pytest.raises(ValueError, match="Expected 2D or 3D weight"):
        moe_marlin.get_w8a8_int8_marlin_weights(torch.empty(shape))


def test_slimquant_marlin_repack_rejects_unaligned_k_dimension() -> None:
    from vllm_hcu.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors_moe_marlin as moe_marlin,
    )

    with pytest.raises(AssertionError, match="K dimension must be divisible"):
        moe_marlin.get_w8a8_int8_marlin_weights(
            torch.empty((2, 3, 5)), k_tile=4
        )


class _HashableConfig:
    def compute_hash(self) -> str:
        return "fixed"


def _vllm_hash(additional_config: dict[str, Any]) -> str:
    config = SimpleNamespace(
        model_config=None,
        cache_config=None,
        parallel_config=None,
        scheduler_config=None,
        device_config=None,
        load_config=None,
        offload_config=None,
        attention_config=None,
        engram_config=None,
        lora_config=None,
        speculative_config=None,
        structured_outputs_config=None,
        profiler_config=None,
        observability_config=_HashableConfig(),
        quant_config=None,
        compilation_config=None,
        kernel_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        additional_config=additional_config,
    )
    return VllmConfig.compute_hash(config)


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({}, "varlen"),
        ({"VLLM_HCU_USE_FLASH_ATTN": "1"}, "classic"),
        ({"VLLM_HCU_USE_FLASH_ATTN_UNIFIED": "1"}, "cutlass"),
        ({"VLLM_HCU_USE_FLASH_ATTN_VARLEN": "1"}, "varlen"),
    ],
)
def test_hcu_flash_attention_mode_is_finalized_before_config_hash(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    expected: str,
) -> None:
    for name in (
        "VLLM_HCU_USE_FLASH_ATTN",
        "VLLM_HCU_USE_FLASH_ATTN_UNIFIED",
        "VLLM_HCU_USE_FLASH_ATTN_VARLEN",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    config = _validation_config(HcuFeatureConfig())
    feature_config = patch_vllm_config.validate_and_update_hcu_config(config)

    assert feature_config.hcu_flash_attn_mode == expected
    assert get_hcu_config(config) == feature_config


@pytest.mark.parametrize(
    ("master", "feature", "expected"),
    [
        ("0", "0", False),
        ("0", "1", False),
        ("1", "0", False),
        ("1", "1", True),
    ],
)
def test_fused_qwen3_rms_rope_policy_is_finalized_before_config_hash(
    monkeypatch: pytest.MonkeyPatch,
    master: str,
    feature: str,
    expected: bool,
) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_ROPE", feature)

    config = _validation_config(HcuFeatureConfig())
    feature_config = patch_vllm_config.validate_and_update_hcu_config(config)

    assert feature_config.fused_qwen3_rms_rope is expected
    assert get_hcu_config(config) == feature_config


@pytest.mark.parametrize(
    ("master", "feature", "expected"),
    [
        ("0", "0", False),
        ("0", "1", False),
        ("1", "0", False),
        ("1", "1", True),
    ],
)
def test_dp_int8_allgather_policy_is_serialized_for_workers(
    monkeypatch: pytest.MonkeyPatch,
    master: str,
    feature: str,
    expected: bool,
) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_DP_INT8_ALLGATHER", feature)

    config = _validation_config(HcuFeatureConfig())
    feature_config = patch_vllm_config.validate_and_update_hcu_config(config)

    assert feature_config.dp_int8_allgather is expected
    assert get_hcu_config(config) == feature_config


def test_dp_int8_allgather_effective_policy_partitions_persistent_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def cache_key(master: str, feature: str) -> str:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        monkeypatch.setenv("VLLM_HCU_DP_INT8_ALLGATHER", feature)
        config = _validation_config(HcuFeatureConfig())
        patch_vllm_config.validate_and_update_hcu_config(config)
        return _vllm_hash(config.additional_config)

    assert cache_key("0", "0") == cache_key("0", "1")
    assert cache_key("1", "0") != cache_key("1", "1")


@pytest.mark.parametrize("name", ["vision_rope", "vision_bias", "qwen3_vl_mlp"])
def test_qwen3_vl_switch_partitions_aot_cache(monkeypatch, name):
    def key(master, child):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        config = _qwen3_vl_config({} if child is None else {"hcu": {name: child}})
        assert getattr(get_hcu_config(config), name) is (
            master == "1" and child is not False
        )
        return _vllm_hash(config.additional_config)

    off, on, restored = [key("1", value) for value in (False, None, False)]
    assert off == restored != on
    assert on == key("1", True)
    assert key("0", False) == key("0", None) == key("0", True)


@pytest.mark.usefixtures("qwen3_vl_defaults")
def test_qwen3_vl_switch_defaults_are_model_specific():
    names = ("vision_rope", "vision_bias", "qwen3_vl_mlp")
    target = get_hcu_config(_qwen3_vl_config({}))
    assert all(getattr(target, name) is True for name in names)
    other = _validation_config(HcuFeatureConfig())
    other.model_config.hf_config = SimpleNamespace(model_type="llama")
    policy = patch_vllm_config.validate_and_update_hcu_config(other)
    assert all(getattr(policy, name) is False for name in names)


def _qwen3_vl_config(additional_config):
    # The upstream EngineArgs passes its additional_config directly to
    # VllmConfig, whose platform hook resolves the policies before hashing.
    config = _validation_config(HcuFeatureConfig())
    config.additional_config = additional_config
    config.model_config.architectures = ["Qwen3VLForConditionalGeneration"]
    config.model_config.hf_config = SimpleNamespace(model_type="qwen3_vl")
    config.parallel_config.tensor_parallel_size = 1
    patch_vllm_config.validate_and_update_hcu_config(config)
    return config


def _qwen3_vl_arg_utils():
    module = _make_arg_utils_module()

    def create_engine_config(self, usage_context=None, headless=False):
        return _qwen3_vl_config(self.additional_config)

    module.EngineArgs.create_engine_config = create_engine_config
    patch_engine_args.apply_to_module(module)
    return module


@pytest.fixture
def isolate_qwen3_vl_hash(monkeypatch):
    # Keep unrelated master-gated hash factors constant across the IPC boundary.
    for switch in (
        "USE_FUSED_RMS_ROPE", "QWEN4_EXP_HC_SP", "DP_INT8_ALLGATHER", "K3_SP_MOE",
    ):
        monkeypatch.setenv("VLLM_HCU_" + switch, "0")


@pytest.mark.usefixtures("isolate_qwen3_vl_hash")
@pytest.mark.parametrize("masters", ["010", "101"])
@pytest.mark.parametrize("entry", [
    "direct", "EngineArgs", "AsyncEngineArgs", "new_EngineArgs", "new_AsyncEngineArgs",
])
@pytest.mark.parametrize("explicit", [True, False])
def test_qwen3_vl_switch_request_reuse(monkeypatch, masters, entry, explicit):
    names = ("vision_rope", "vision_bias", "qwen3_vl_mlp")
    request = {"hcu": dict.fromkeys(names, True) if explicit else {}, "other": [7]}
    original = copy.deepcopy(request)
    module = _qwen3_vl_arg_utils()
    args = None
    configs, hashes = [], []
    for master in masters:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        if entry == "direct":
            config = _qwen3_vl_config(request)
        else:
            if args is None or entry.startswith("new_"):
                cls = getattr(module, entry.removeprefix("new_"))
                args = cls(additional_config=request)
            config = args.create_engine_config()
            raw = get_hcu_config(args)
            expected_request = True if explicit else None
            assert all(getattr(raw, name) is expected_request for name in names)
        assert request == original
        resolved = get_hcu_config(config)
        assert all(getattr(resolved, name) is (master == "1") for name in names)
        assert config.additional_config["other"] is request["other"]
        assert config.additional_config is not request
        configs.append(config)
        hashes.append(_vllm_hash(config.additional_config))
    assert hashes[0] == hashes[2] != hashes[1]
    for config, master, key in zip(configs, masters, hashes):
        assert _vllm_hash(config.additional_config) == key
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if master == "1" else "1")
        worker = pickle.loads(pickle.dumps(config))
        policy = patch_vllm_config.validate_and_update_hcu_config(worker)
        assert all(getattr(policy, name) is (master == "1") for name in names)
        assert _vllm_hash(worker.additional_config) == key
        # Reusing a complete, JSON-round-tripped public payload starts a new
        # engine. Its fields alone must never certify prior validation.
        fresh = _qwen3_vl_config(json.loads(json.dumps(config.additional_config)))
        fresh_policy = get_hcu_config(fresh)
        assert all(getattr(fresh_policy, name) is False for name in names)


@pytest.mark.usefixtures("isolate_qwen3_vl_hash")
@pytest.mark.parametrize("master", ["0", "1"])
@pytest.mark.parametrize("explicit", [False, True])
def test_qwen3_vl_switch_survives_vllm_replace(monkeypatch, master, explicit):
    from vllm.config.utils import config, replace

    # Use the real Pydantic constructor and vLLM copy helpers without weights.
    @config
    class Config:
        additional_config: dict
        model_config: object
        compilation_config: object
        parallel_config: object
        scheduler_config: object
        speculative_config: object
        kernel_config: object
        kv_transfer_config: object

        def __post_init__(self):
            patch_vllm_config.validate_and_update_hcu_config(self)

    names = ("vision_rope", "vision_bias", "qwen3_vl_mlp")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    model = _FakeModelConfig(_FakeHFConfig("vision"))
    model.hf_config.model_type = "qwen3_vl"
    model.architectures = ["Qwen3VLForConditionalGeneration"]
    model.is_multimodal_model = True
    request = {"hcu": dict.fromkeys(names, True)} if explicit else {}
    original = copy.deepcopy(request)
    inputs = _validation_config(HcuFeatureConfig())
    inputs.additional_config = request
    inputs.model_config = model
    parent = Config(**vars(inputs))
    key = _vllm_hash(parent.additional_config)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if master == "1" else "1")
    text = _FakeHFConfig("text")
    text.architectures = ["Qwen3ForCausalLM"]
    for clone in (replace(parent), VllmConfig.with_hf_config(parent, text)):
        policy = patch_vllm_config.validate_and_update_hcu_config(clone)
        assert all(getattr(policy, name) is (master == "1") for name in names)
        assert _vllm_hash(clone.additional_config) == key
        assert _vllm_hash(parent.additional_config) == key
    # Even a validated sidecar is a request when supplied to a new engine.
    payload = parent.additional_config
    for reused in (
        payload, copy.copy(payload), copy.deepcopy(payload),
        dataclasses.asdict(parent)["additional_config"],
    ):
        inputs.additional_config = reused
        inputs.compilation_config = _ValidationCompilation()
        fresh = Config(**vars(inputs))
        fresh_policy = get_hcu_config(fresh)
        assert all(getattr(fresh_policy, name) is False for name in names)
        assert (_vllm_hash(fresh.additional_config) == key) is (master == "0")
        assert _vllm_hash(parent.additional_config) == key
    edited = copy.deepcopy(payload)
    edited["hcu"].update(dict.fromkeys(names, True))
    inputs.additional_config = edited
    inputs.compilation_config = _ValidationCompilation()
    fresh = Config(**vars(inputs))
    fresh_policy = get_hcu_config(fresh)
    assert all(getattr(fresh_policy, name) is (master == "0") for name in names)

    # A shallow copy retains its original compilation owner. An edited
    # policy is still a new request, even when passed via vLLM replace().
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    disabled = Config(**{**vars(inputs), "additional_config": request})
    off_key = _vllm_hash(disabled.additional_config)
    for changed in (names[:1], names):
        edited = dict(disabled.additional_config)
        edited["hcu"] = copy.copy(edited["hcu"])
        edited["hcu"].update(dict.fromkeys(changed, True))
        clone = replace(disabled, additional_config=edited)
        policy = get_hcu_config(clone)
        assert all(getattr(policy, name) is False for name in names)
        assert _vllm_hash(clone.additional_config) == off_key
        assert _vllm_hash(disabled.additional_config) == off_key

    # Replacing the payload with public input starts a new request.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if master == "1" else "1")
    fresh = replace(parent, additional_config=request)
    fresh_policy = get_hcu_config(fresh)
    assert all(getattr(fresh_policy, name) is (master == "0") for name in names)
    assert request == original


@pytest.mark.parametrize("master", ["0", "1"])
def test_qwen3_vl_switch_retention_and_retry(monkeypatch, master):
    module = _make_arg_utils_module()
    attempts = 0

    def create_engine_config(self, usage_context=None, headless=False):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("failed launch")
        config = _qwen3_vl_config(self.additional_config)
        if attempts == 2:
            set_hcu_config(config, vision_rope=master == "0")
        return config

    module.EngineArgs.create_engine_config = create_engine_config
    patch_engine_args.apply_to_module(module)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    args = module.EngineArgs(additional_config={"hcu": {"vision_rope": True}})
    with pytest.raises(RuntimeError, match="failed launch"):
        args.create_engine_config()
    with pytest.raises(PatchCompatibilityError, match="did not retain.*vision_rope"):
        args.create_engine_config()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert get_hcu_config(args.create_engine_config()).vision_rope is True


@pytest.mark.parametrize("masters", ["010", "101"])
@torch.no_grad()
def test_qwen3_vl_switch_vision_rope_same_process(monkeypatch, masters):
    from unittest.mock import Mock

    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor import custom_op
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    from vllm_hcu.ops import vision_rope

    monkeypatch.setattr(
        custom_op, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    monkeypatch.setattr(vision_rope, "on_gfx946", lambda: True)
    args = _qwen3_vl_arg_utils().EngineArgs()
    instances = []
    for master in masters:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        config = args.create_engine_config()
        config.compilation_config = CompilationConfig(custom_ops=["all"])
        with set_current_vllm_config(config):
            instances.append(ApplyRotaryEmb(enforce_enable=True))

    # Exercise all instances after the final switch, outside the config context.
    with FakeTensorMode():
        x = torch.empty(2, 4, 16, 72, device="cuda:0", dtype=torch.bfloat16)
        table = torch.empty(4, 36, device=x.device, dtype=x.dtype)
        for master, op in zip(masters, instances):
            op._apply_vision_rope = Mock(return_value=x)
            op.apply_rotary_emb_flash_attn = Mock(return_value=x)
            op(x, table, table)
            assert op._apply_vision_rope.call_count == int(master)
            assert op.apply_rotary_emb_flash_attn.call_count == 1 - int(master)


@pytest.mark.usefixtures("isolate_qwen3_vl_hash")
@pytest.mark.parametrize(
    "master,children",
    [(None, "111"), ("1", "111"), ("1", "000"), ("0", "111"),
     ("1", "100"), ("1", "010"), ("1", "001")],
)
@pytest.mark.parametrize("request_kind", ["defaults", "engine_args", "nested"])
@torch.no_grad()
def test_qwen3_vl_switch_worker_dispatch(monkeypatch, master, children, request_kind):
    import importlib.util
    from unittest.mock import Mock

    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.model_executor import custom_op
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    from vllm_hcu.model_executor.layers import qwen3_vl_mlp as mlp
    from vllm_hcu.ops import vision_bias, vision_rope

    # Import once, then construct layers under different engine policies.
    names = ("vision_rope", "vision_bias", "qwen3_vl_mlp")
    if master is None:
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
        master = "1"
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    # Leave enabled fields unset to test defaults alongside individual opt-outs.
    requested = {
        name: child == "1" for name, child in zip(names, children)
        if request_kind == "engine_args" or child == "0"
    }
    expected = [master == child == "1" for child in children]
    additional = {"hcu": requested} if requested else {}
    if request_kind == "nested":
        # An unrelated nested mapping must never override the effective policy.
        additional["additional_config"] = {
            "hcu": {name: not value for name, value in zip(names, expected)}
        }

    module = _qwen3_vl_arg_utils()
    args = module.EngineArgs(additional_config=additional)
    config = args.create_engine_config()
    engine_policy = get_hcu_config(config)
    assert [getattr(engine_policy, name) for name in names] == expected
    worker = pickle.loads(pickle.dumps(config))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if master == "1" else "1")
    policy = patch_vllm_config.validate_and_update_hcu_config(worker)
    assert [getattr(policy, name) for name in names] == expected
    assert _vllm_hash(worker.additional_config) == _vllm_hash(config.additional_config)

    # Native linear layers may already own these names in the test process.
    spec = importlib.util.spec_from_file_location(
        "vllm_hcu.model_executor.layers._test_linear",
        REPO / "vllm_hcu/model_executor/layers/linear.py",
    )
    linear = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as registration:
        registration.setattr(custom_op, "op_registry", {})
        spec.loader.exec_module(linear)
    monkeypatch.setattr(linear.henvs, "VLLM_USE_NN", True)
    monkeypatch.setattr(linear.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(mlp, "on_gfx946", lambda: True)
    monkeypatch.setattr(mlp, "_bolt_gemm", Mock())
    monkeypatch.setattr(vision_rope, "on_gfx946", lambda: True)
    worker.compilation_config = CompilationConfig()
    with set_current_vllm_config(worker):
        method = linear.UnquantizedLinearMethod()
        op = ApplyRotaryEmb(enforce_enable=True)

    project, add_bias, fused = Mock(), Mock(), Mock()
    monkeypatch.setattr(mlp, "project", project)
    monkeypatch.setattr(vision_bias, "add_vision_bias", add_bias)
    monkeypatch.setattr(op, "_apply_vision_rope", fused)
    fallback = Mock()
    monkeypatch.setattr(ApplyRotaryEmb, "forward_hip", fallback)
    monkeypatch.setattr(ApplyRotaryEmb, "forward_native", fallback)
    with FakeTensorMode():
        def tensor(*shape):
            return torch.empty(*shape, device="cuda:0", dtype=torch.bfloat16)

        method.apply(SimpleNamespace(weight=tensor(4096, 24576)), tensor(16, 4096))
        method.apply(SimpleNamespace(weight=tensor(8, 1152)), tensor(4, 1, 8), tensor(1152))
        x, table = tensor(2, 4, 16, 72), tensor(4, 36)
        op.forward_hip(x, table, table)
        op.forward_native(x, table, table)
    rope, bias, mlp_enabled = expected
    assert project.call_count == int(mlp_enabled)
    assert add_bias.call_count == int(bias)
    assert fused.call_count == (2 if rope else 0)
    assert fallback.call_count == (0 if rope else 2)


def test_fused_qwen3_rms_rope_effective_policy_partitions_persistent_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A 0 -> 1 restart must not load the graph persisted for feature-off."""

    # The master switch also gates Qwen4Exp HC SP; hold it off so only the
    # Qwen3 fusion policy varies here.
    monkeypatch.setenv("VLLM_HCU_QWEN4_EXP_HC_SP", "0")

    def cache_key(master: str, feature: str) -> str:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_ROPE", feature)
        config = _validation_config(HcuFeatureConfig())
        patch_vllm_config.validate_and_update_hcu_config(config)
        return _vllm_hash(config.additional_config)

    disabled_key = cache_key("1", "0")
    disabled_graph = tmp_path / disabled_key / "graph.py"
    disabled_graph.parent.mkdir()
    disabled_graph.write_text("torch.ops.aten.rms_norm\n", encoding="utf-8")

    enabled_key = cache_key("1", "1")
    enabled_graph = tmp_path / enabled_key / "graph.py"
    if not enabled_graph.exists():
        enabled_graph.parent.mkdir()
        enabled_graph.write_text(
            "torch.ops.vllm.hcu_fused_rms_rotary_embedding\n",
            encoding="utf-8",
        )

    # Both master-off combinations collapse onto the same effective policy,
    # while the only graph-changing transition receives a distinct cache key.
    assert cache_key("0", "0") == cache_key("0", "1")
    assert cache_key("0", "1") == disabled_key
    assert enabled_key != disabled_key
    assert "hcu_fused_rms_rotary_embedding" in enabled_graph.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("master", "feature", "expected"),
    [
        ("0", "0", False),
        ("0", "1", False),
        ("1", "0", False),
        ("1", "1", True),
    ],
)
def test_k3_sp_moe_policy_is_finalized_before_config_hash(
    monkeypatch: pytest.MonkeyPatch,
    master: str,
    feature: str,
    expected: bool,
) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_K3_SP_MOE", feature)

    config = _validation_config(HcuFeatureConfig())
    feature_config = patch_vllm_config.validate_and_update_hcu_config(config)

    assert feature_config.k3_sp_moe is expected
    assert get_hcu_config(config) == feature_config


def test_k3_sp_moe_effective_policy_partitions_persistent_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A 0 -> 1 restart must not load the graph persisted for SP-off.

    Review scenario: SP-on mutates o_proj.reduce_results and registers the
    hcu_k3_sp_* collectives, neither of which participates in the vLLM
    config hash by itself -- so the effective switch must be persisted.

    The master also gates Qwen3 fusion and Qwen4Exp HC SP; hold both off so
    only the K3 SP policy varies across the master here (otherwise the
    master-off "collapse" equality would be broken by those siblings, as in
    the Qwen3 test above). Pin the remaining master-gated sibling too so the
    assertion never depends on the CI environment.
    """
    monkeypatch.setenv("VLLM_HCU_USE_FUSED_RMS_ROPE", "0")
    monkeypatch.setenv("VLLM_HCU_QWEN4_EXP_HC_SP", "0")
    monkeypatch.setenv("VLLM_HCU_DP_INT8_ALLGATHER", "0")

    def cache_key(master: str, feature: str) -> str:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        monkeypatch.setenv("VLLM_HCU_K3_SP_MOE", feature)
        config = _validation_config(HcuFeatureConfig())
        patch_vllm_config.validate_and_update_hcu_config(config)
        return _vllm_hash(config.additional_config)

    disabled_key = cache_key("1", "0")
    disabled_graph = tmp_path / disabled_key / "graph.py"
    disabled_graph.parent.mkdir()
    disabled_graph.write_text("torch.ops.aten.reduce_scatter\n", encoding="utf-8")

    enabled_key = cache_key("1", "1")
    assert enabled_key != disabled_key
    enabled_graph = tmp_path / enabled_key / "graph.py"
    if not enabled_graph.exists():
        enabled_graph.parent.mkdir()
        enabled_graph.write_text(
            "torch.ops.vllm.hcu_k3_sp_reduce_scatter\n", encoding="utf-8"
        )
    assert "hcu_k3_sp_reduce_scatter" in enabled_graph.read_text(encoding="utf-8")

    # Master off collapse: SP is refused, so it cannot change any graph.
    assert cache_key("0", "0") == cache_key("0", "1")
    assert cache_key("0", "1") == disabled_key


def test_hcu_feature_config_field_registries_stay_in_sync():
    """A new HcuFeatureConfig field must hit every registry.

    from_mapping rejects fields missing from _FEATURE_FIELDS (persisted
    payloads become unloadable), and _BOOLEAN_FIELDS misses silently skip
    type validation. This pins the trio: dataclass fields == field
    registries, and every bool field is declared bool.
    """
    from dataclasses import fields

    from vllm_hcu.patch import config as config_module

    dataclass_names = {f.name for f in fields(HcuFeatureConfig)}
    assert dataclass_names == set(config_module._FEATURE_FIELDS)
    for field in fields(HcuFeatureConfig):
        if field.type is bool:
            assert field.name in config_module._BOOLEAN_FIELDS, field.name


def test_varlen_flash_attention_uses_64_token_cache_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.fixtures.flash_attention import load_hcu_flash_attention_module
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm_hcu.platforms import envs as hcu_envs
    from vllm_hcu.platforms.hcu import HCUPlatform

    HcuFlashAttentionBackend = load_hcu_flash_attention_module(
        monkeypatch
    ).HcuFlashAttentionBackend

    class _NoFullGraphs:
        @staticmethod
        def has_full_cudagraphs() -> bool:
            return False

    monkeypatch.setattr(
        hcu_envs,
        "VLLM_HCU_FLASH_ATTN_BLOCK_ALIGNMENT_SIZE",
        128,
    )
    monkeypatch.setattr(hcu_envs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    config = _validation_config(
        HcuFeatureConfig(hcu_flash_attn_mode="varlen")
    )
    config.compilation_config.cudagraph_mode = _NoFullGraphs()
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.distributed_executor_backend = "uni"
    config.parallel_config.worker_cls = "auto"
    config.cache_config = SimpleNamespace(
        user_specified_block_size=False,
        block_size=16,
        kv_cache_dtype_skip_layers=[],
    )
    config.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.FLASH_ATTN
    )
    config.model_config.is_hybrid = False
    monkeypatch.setattr(
        HCUPlatform,
        "_find_non_ssm_backend",
        classmethod(lambda cls, vllm_config: HcuFlashAttentionBackend),
    )

    HCUPlatform.update_block_size_for_backend(config)

    assert config.cache_config.block_size == 64


def test_sparse_cache_normalization_tolerates_missing_attention_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
    from vllm_hcu.platforms.hcu import HCUPlatform

    config = _validation_config(HcuFeatureConfig())
    config.compilation_config.cudagraph_mode = SimpleNamespace(
        has_full_cudagraphs=lambda: False
    )
    config.parallel_config.worker_cls = "custom"
    config.parallel_config.distributed_executor_backend = "uni"
    config.cache_config = SimpleNamespace(
        user_specified_block_size=True,
        block_size=64,
        cache_dtype="fp8_e4m3",
    )
    config.attention_config = None
    monkeypatch.setattr(IMPORT_COORDINATOR, "drain_ready_callbacks", lambda: None)
    monkeypatch.setattr(
        patch_vllm_config,
        "validate_and_update_hcu_config",
        lambda vllm_config: HcuFeatureConfig(),
    )

    HCUPlatform.check_and_update_config(config)

    assert config.cache_config.cache_dtype == "fp8_e4m3"


@pytest.mark.parametrize(
    "parallel_dimension",
    ["prefill_context_parallel_size", "decode_context_parallel_size"],
)
def test_deepep_auto_platform_final_graph_policy_disables_piecewise(
    monkeypatch: pytest.MonkeyPatch,
    parallel_dimension: str,
) -> None:
    from vllm.config.compilation import CUDAGraphMode
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
    from vllm_hcu.patch.platform.framework_opt import patch_multiproc_executor
    from vllm_hcu.platforms.hcu import HCUPlatform

    if parallel_dimension == "prefill_context_parallel_size":
        from tests.runtime_patch.test_glm52_pcp_config import _make_pcp_config

        config = _make_pcp_config(
            architecture="DeepseekV4ForCausalLM",
            use_mla=True,
            pcp=2,
            dp=1,
            enable_expert_parallel=True,
            enforce_eager=True,
            all2all_backend="deepep_low_latency",
            moe_backend="auto",
        )
        config.additional_config = {
            "hcu": HcuFeatureConfig(deepep_auto=True).to_dict()
        }
        config.compilation_config = _ValidationCompilation()
        config.scheduler_config = SimpleNamespace(max_num_batched_tokens=256)
        config.model_config.max_model_len = 4096
        config.parallel_config.use_ubatching = False
        config.cache_config.user_specified_block_size = True
        config.cache_config.block_size = 64
        config.cache_config.kv_cache_dtype_skip_layers = []
    else:
        config = _validation_config(HcuFeatureConfig(deepep_auto=True))
        config.model_config.architectures = ["DeepseekV4ForCausalLM"]
        config.model_config.enforce_eager = False
        config.parallel_config.all2all_backend = "deepep_low_latency"
        config.parallel_config.data_parallel_size = 4
        config.parallel_config.enable_expert_parallel = True
        config.parallel_config.enable_eplb = False
        config.parallel_config.use_ubatching = False
        config.cache_config = None
        config.attention_config = None
    config.parallel_config.worker_cls = "custom"
    config.parallel_config.distributed_executor_backend = "uni"
    setattr(config.parallel_config, parallel_dimension, 2)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY

    monkeypatch.setattr(IMPORT_COORDINATOR, "drain_ready_callbacks", lambda: None)
    monkeypatch.setattr(
        patch_multiproc_executor,
        "select_hcu_multiproc_executor",
        lambda _vllm_config: None,
    )

    HCUPlatform.check_and_update_config(config)

    assert config.compilation_config.cudagraph_mode is CUDAGraphMode.NONE


def test_sparse_flashmla_sets_engine_cache_block_size_before_worker_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR
    from vllm_hcu.platforms.hcu import HCUPlatform

    class _NoFullGraphs:
        @staticmethod
        def has_full_cudagraphs() -> bool:
            return False

    config = _validation_config(HcuFeatureConfig())
    config.compilation_config.cudagraph_mode = _NoFullGraphs()
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.distributed_executor_backend = "uni"
    config.parallel_config.worker_cls = "auto"
    config.cache_config = SimpleNamespace(
        user_specified_block_size=False,
        block_size=16,
        cache_dtype="fp8_e4m3",
        kv_cache_dtype_skip_layers=[],
    )
    config.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.FLASHMLA_SPARSE
    )
    config.model_config.is_hybrid = False
    monkeypatch.setattr(IMPORT_COORDINATOR, "drain_ready_callbacks", lambda: None)
    monkeypatch.setattr(
        patch_vllm_config,
        "validate_and_update_hcu_config",
        lambda vllm_config: HcuFeatureConfig(),
    )

    HCUPlatform.check_and_update_config(config)

    assert config.cache_config.block_size == 64
    assert config.cache_config.cache_dtype == "fp8_ds_mla"

    config.cache_config.block_size = 16

    class IndexerBackend:
        @staticmethod
        def get_preferred_block_size(_default):
            return 16

        @staticmethod
        def get_name():
            return "DEEPSEEK_V32_INDEXER"

    monkeypatch.setattr(
        HCUPlatform,
        "_find_non_ssm_backend",
        classmethod(lambda cls, vllm_config: IndexerBackend),
    )
    HCUPlatform.update_block_size_for_backend(config)

    assert config.cache_config.block_size == 64


def test_sparse_flashmla_preserves_upstream_hybrid_block_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm_hcu.platforms.hcu import HCUPlatform

    config = _validation_config(HcuFeatureConfig())
    config.cache_config = SimpleNamespace(
        user_specified_block_size=False,
        block_size=64,
        kv_cache_dtype_skip_layers=[],
    )
    config.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.FLASHMLA_SPARSE
    )
    config.model_config.is_hybrid = True

    class FlashMLABackend:
        @staticmethod
        def get_preferred_block_size(_default):
            return 64

        @staticmethod
        def get_name():
            return "FLASHMLA_SPARSE"

    monkeypatch.setattr(
        HCUPlatform,
        "_find_non_ssm_backend",
        classmethod(lambda cls, vllm_config: FlashMLABackend),
    )

    def _align_hybrid_block_size(cls, vllm_config, backend_cls):
        del cls, backend_cls
        vllm_config.cache_config.block_size = 1152

    monkeypatch.setattr(
        HCUPlatform,
        "_align_hybrid_block_size",
        classmethod(_align_hybrid_block_size),
    )

    HCUPlatform.update_block_size_for_backend(config)

    assert config.cache_config.block_size == 1152


def test_deepseek_v4_aligns_explicit_block_with_sparse_backend_and_compressor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm_hcu.platforms.hcu import HCUPlatform

    config = _validation_config(HcuFeatureConfig())
    config.cache_config = SimpleNamespace(
        user_specified_block_size=True,
        block_size=64,
        kv_cache_dtype_skip_layers=[],
    )
    config.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.FLASHMLA_SPARSE
    )
    config.model_config.architectures = ["DeepseekV4ForCausalLM"]
    config.model_config.hf_config = SimpleNamespace(
        compress_ratios=[0, 4, 128, 4, 128]
    )
    config.model_config.is_hybrid = False

    class FlashMLABackend:
        @staticmethod
        def get_name():
            return "FLASHMLA_SPARSE"

    monkeypatch.setattr(
        HCUPlatform,
        "_find_non_ssm_backend",
        classmethod(lambda cls, vllm_config: FlashMLABackend),
    )

    HCUPlatform.update_block_size_for_backend(config)

    assert config.cache_config.block_size == 256


@pytest.mark.parametrize(
    ("backend_name", "expected_path"),
    [
        (
            "FLASH_ATTN",
            "vllm_hcu.v1.attention.backends.flash_attn."
            "HcuFlashAttentionBackend",
        ),
        (
            "TRITON_ATTN",
            "vllm_hcu.v1.attention.backends.triton_attn."
            "HcuTritonAttentionBackend",
        ),
    ],
)
def test_explicit_attention_backend_restores_hcu_registration(
    monkeypatch: pytest.MonkeyPatch,
    backend_name: str,
    expected_path: str,
) -> None:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_hcu.platforms.hcu import HCUPlatform

    class AvailableBackend:
        @classmethod
        def validate_configuration(cls, **_kwargs) -> list[str]:
            return []

    backend = AttentionBackendEnum[backend_name]
    was_overridden = backend.is_overridden()
    previous_path = backend.get_path()
    # The source worktree does not contain the installed hcu_ops extension.
    # Keep class validation available while exercising the real registry path.
    def get_available_hcu_backend(selected_backend):
        assert selected_backend.get_path() == expected_path
        return AvailableBackend

    monkeypatch.setattr(
        AttentionBackendEnum,
        "get_class",
        get_available_hcu_backend,
    )
    monkeypatch.setattr(
        HCUPlatform,
        "get_device_capability",
        classmethod(lambda _cls: DeviceCapability(9, 3)),
    )
    selector_config = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype=None,
        block_size=None,
    )

    try:
        backend.clear_override()
        selected_path = HCUPlatform.get_attn_backend_cls(
            backend,
            selector_config,
        )
    finally:
        backend.clear_override()
        if was_overridden:
            register_backend(backend, previous_path)

    assert selected_path == expected_path


@pytest.mark.parametrize("backend_name", ["FLASH_ATTN", "TRITON_ATTN"])
def test_custom_ops_master_off_preserves_explicit_dense_attention_backend(
    monkeypatch: pytest.MonkeyPatch,
    backend_name: str,
) -> None:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_hcu.platforms.hcu import HCUPlatform

    class AvailableBackend:
        @classmethod
        def validate_configuration(cls, **_kwargs) -> list[str]:
            return []

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(
        AttentionBackendEnum,
        "get_class",
        lambda _self: AvailableBackend,
    )
    monkeypatch.setattr(
        HCUPlatform,
        "get_device_capability",
        classmethod(lambda _cls: DeviceCapability(9, 3)),
    )
    selector_config = AttentionSelectorConfig(
        head_size=256,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=None,
    )
    selected_backend = AttentionBackendEnum[backend_name]

    selected_path = HCUPlatform.get_attn_backend_cls(
        selected_backend,
        selector_config,
    )

    assert selected_path == selected_backend.get_path()


@pytest.mark.parametrize(
    ("custom_ops", "selected_backend_name", "expected_backend_name"),
    [
        ("1", None, "FLASHMLA"),
        ("1", "FLASHMLA", "FLASHMLA"),
        ("1", "TRITON_MLA", "TRITON_MLA"),
        ("0", None, "TRITON_MLA"),
        ("0", "FLASHMLA", "TRITON_MLA"),
        ("0", "TRITON_MLA", "TRITON_MLA"),
    ],
)
def test_dense_mla_selection_obeys_custom_ops_master(
    monkeypatch: pytest.MonkeyPatch,
    custom_ops: str,
    selected_backend_name: str | None,
    expected_backend_name: str,
) -> None:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_hcu.platforms.hcu import HCUPlatform

    class AvailableBackend:
        @classmethod
        def validate_configuration(cls, **_kwargs) -> list[str]:
            return []

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom_ops)
    monkeypatch.setattr(
        AttentionBackendEnum,
        "get_class",
        lambda _self: AvailableBackend,
    )
    monkeypatch.setattr(
        HCUPlatform,
        "get_device_capability",
        classmethod(lambda _cls: DeviceCapability(9, 3)),
    )
    selector_config = AttentionSelectorConfig(
        head_size=192,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=None,
        use_mla=True,
    )
    selected_backend = (
        None
        if selected_backend_name is None
        else AttentionBackendEnum[selected_backend_name]
    )

    selected_path = HCUPlatform.get_attn_backend_cls(
        selected_backend,
        selector_config,
    )

    assert selected_path == AttentionBackendEnum[expected_backend_name].get_path()


@pytest.mark.parametrize("selected_backend_name", [None, "FLASHMLA_SPARSE"])
def test_sparse_mla_keeps_boltops_fallback_under_custom_ops_master_off(
    monkeypatch: pytest.MonkeyPatch,
    selected_backend_name: str | None,
) -> None:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_hcu.platforms.hcu import HCUPlatform

    class AvailableBackend:
        @classmethod
        def validate_configuration(cls, **_kwargs) -> list[str]:
            return []

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(
        AttentionBackendEnum,
        "get_class",
        lambda _self: AvailableBackend,
    )
    monkeypatch.setattr(
        HCUPlatform,
        "get_device_capability",
        classmethod(lambda _cls: DeviceCapability(9, 3)),
    )
    selector_config = AttentionSelectorConfig(
        head_size=192,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=None,
        use_mla=True,
        use_sparse=True,
    )
    selected_backend = (
        None
        if selected_backend_name is None
        else AttentionBackendEnum[selected_backend_name]
    )

    selected_path = HCUPlatform.get_attn_backend_cls(
        selected_backend,
        selector_config,
    )

    assert selected_path == AttentionBackendEnum.FLASHMLA_SPARSE.get_path()


@pytest.mark.parametrize("explicit", [True, False])
def test_dense_mla_master_off_preserves_third_party_flashmla_override(
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_hcu.platforms.hcu import HCUPlatform

    class AvailableBackend:
        @classmethod
        def validate_configuration(cls, **_kwargs) -> list[str]:
            return []

    backend = AttentionBackendEnum.FLASHMLA
    was_overridden = backend.is_overridden()
    previous_path = backend.get_path()
    third_party_path = "third_party.attention.CustomFlashMLABackend"
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(
        AttentionBackendEnum,
        "get_class",
        lambda _self: AvailableBackend,
    )
    monkeypatch.setattr(
        HCUPlatform,
        "get_device_capability",
        classmethod(lambda _cls: DeviceCapability(9, 3)),
    )
    selector_config = AttentionSelectorConfig(
        head_size=192,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=None,
        use_mla=True,
    )

    try:
        register_backend(backend, third_party_path)
        selected_path = HCUPlatform.get_attn_backend_cls(
            backend if explicit else None,
            selector_config,
        )
    finally:
        backend.clear_override()
        if was_overridden:
            register_backend(backend, previous_path)

    assert selected_path == third_party_path


@pytest.mark.parametrize("explicit", [True, False])
def test_attention_selection_preserves_third_party_override(
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm_hcu.platforms.hcu import HCUPlatform

    class AvailableBackend:
        @classmethod
        def validate_configuration(cls, **_kwargs) -> list[str]:
            return []

    backend = AttentionBackendEnum.FLASH_ATTN
    was_overridden = backend.is_overridden()
    previous_path = backend.get_path()
    third_party_path = "third_party.attention.CustomFlashAttentionBackend"
    monkeypatch.setattr(
        AttentionBackendEnum,
        "get_class",
        lambda _self: AvailableBackend,
    )
    monkeypatch.setattr(
        HCUPlatform,
        "get_device_capability",
        classmethod(lambda _cls: DeviceCapability(9, 3)),
    )
    selector_config = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype=None,
        block_size=None,
    )

    try:
        register_backend(backend, third_party_path)
        selected_path = HCUPlatform.get_attn_backend_cls(
            backend if explicit else None,
            selector_config,
        )
    finally:
        backend.clear_override()
        if was_overridden:
            register_backend(backend, previous_path)

    assert selected_path == third_party_path


@pytest.mark.usefixtures("qwen3_vl_defaults")
def test_cutlass_block_first_mooncake_defers_to_worker_capability_gates() -> None:
    config = _validation_config(HcuFeatureConfig(hcu_flash_attn_mode="cutlass"))
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeConnector",
        kv_connector_extra_config={},
    )

    assert patch_vllm_config.validate_and_update_hcu_config(config) == (
        HcuFeatureConfig(
            hcu_flash_attn_mode="cutlass",
            vision_rope=False, vision_bias=False, qwen3_vl_mlp=False,
            glm53_kda_cp_head_shard=False, glm53_pcp_mtp_sync=False,
        )
    )


def test_sidecar_changes_upstream_hash_and_crosses_serialization_boundaries() -> None:
    disabled = {"hcu": HcuFeatureConfig().to_dict()}
    enabled = {"hcu": HcuFeatureConfig(
        enable_custom_sp=True, vision_rope=True, vision_bias=True, qwen3_vl_mlp=True
    ).to_dict()}
    assert _vllm_hash(disabled) != _vllm_hash(enabled)

    assert json.loads(json.dumps(enabled)) == enabled
    assert pickle.loads(pickle.dumps(enabled)) == enabled

    context = multiprocessing.get_context("spawn")
    # Spawn the config reader directly. A target defined in this test module
    # also imports the entire vLLM runtime before it can deserialize the config.
    payload = SimpleNamespace(additional_config=enabled)
    with context.Pool(1) as pool:
        result = pool.apply_async(get_hcu_config, (payload,))
        assert result.get(timeout=30).to_dict() == enabled["hcu"]


@pytest.mark.parametrize(
    ("master", "value", "expected"),
    [
        ("1", None, True),
        ("1", "0", False),
        ("1", "1", True),
        ("0", None, False),
        ("0", "1", False),
    ],
)
def test_qwen4_exp_hc_sp_policy_partitions_persistent_cache(
    monkeypatch: pytest.MonkeyPatch,
    master: str,
    value: str | None,
    expected: bool,
) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)

    def resolve(raw: str | None):
        if raw is None:
            monkeypatch.delenv("VLLM_HCU_QWEN4_EXP_HC_SP", raising=False)
        else:
            monkeypatch.setenv("VLLM_HCU_QWEN4_EXP_HC_SP", raw)
        config = _validation_config(HcuFeatureConfig())
        return config, patch_vllm_config.validate_and_update_hcu_config(config)

    config, feature_config = resolve(value)
    assert feature_config.qwen4_exp_hc_sp is expected
    assert get_hcu_config(config) == feature_config
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    off_key = _vllm_hash(resolve("0")[0].additional_config)
    on_key = _vllm_hash(resolve("1")[0].additional_config)
    assert off_key != on_key


@pytest.mark.parametrize(
    ("lora", "compiler_sp", "expected"),
    [(False, False, True), (True, False, False), (False, True, False), (True, True, False)],
)
def test_qwen4_exp_hc_sp_falls_back_with_lora_or_compiler_sp(
    monkeypatch: pytest.MonkeyPatch,
    lora: bool,
    compiler_sp: bool,
    expected: bool,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_QWEN4_EXP_HC_SP", raising=False)
    config = _validation_config(HcuFeatureConfig())
    if lora:
        config.lora_config = SimpleNamespace()
    config.compilation_config.pass_config = SimpleNamespace(enable_sp=compiler_sp)

    feature_config = patch_vllm_config.validate_and_update_hcu_config(config)
    assert feature_config.qwen4_exp_hc_sp is expected


@pytest.mark.parametrize("architecture", [
    "DeepseekV4ForCausalLM", "DeepSeekV4MTPModel",
])
@pytest.mark.parametrize("pcp", [2, 4, 8])
def test_deepep_auto_accepts_deepseek_v4_pcp_without_dp(pcp, architecture):
    from tests.runtime_patch.test_glm52_pcp_config import _make_pcp_config

    config = _make_pcp_config(
        architecture=architecture, pcp=pcp,
        all2all_backend="deepep_low_latency", enable_eplb=False,
    )
    config.additional_config = {
        "hcu": HcuFeatureConfig(deepep_auto=True, moe_backend="deep_gemm").to_dict()
    }
    config.compilation_config = _ValidationCompilation()
    config.scheduler_config = SimpleNamespace(max_num_batched_tokens=32768)
    result = patch_vllm_config.validate_and_update_hcu_config(config)
    assert result.deepep_auto
    assert config.parallel_config._vllm_hcu_deepep_auto
    assert config.parallel_config.data_parallel_size == 1


@pytest.mark.parametrize("architecture,pcp", [
    ("GlmMoeDsaForCausalLM", 2),
    ("GlmMoeDsaForCausalLM", 4),
    ("GlmMoeDsaForCausalLM", 8),
    ("Glm5NextForCausalLM", 8),
])
def test_deepep_auto_rejects_non_v4_pcp_only_topology(architecture, pcp):
    from tests.runtime_patch.test_glm52_pcp_config import _make_pcp_config

    config = _make_pcp_config(
        architecture=architecture, pcp=pcp, tp=1,
        hybrid=architecture == "Glm5NextForCausalLM",
        all2all_backend="deepep_low_latency",
    )
    config.additional_config = {
        "hcu": HcuFeatureConfig(deepep_auto=True, moe_backend="deep_gemm").to_dict()
    }
    config.compilation_config = _ValidationCompilation()
    config.scheduler_config = SimpleNamespace(max_num_batched_tokens=32768)
    with pytest.raises(ValueError, match="PCP-only.*DeepSeek V4"):
        patch_vllm_config.validate_and_update_hcu_config(config)


def test_deepep_auto_keeps_glm_dp_ep_without_pcp():
    config = _validation_config(HcuFeatureConfig(deepep_auto=True))
    config.model_config.architectures = ["GlmMoeDsaForCausalLM"]
    config.parallel_config.data_parallel_size = 2
    config.parallel_config.enable_expert_parallel = True
    config.parallel_config.all2all_backend = "deepep_low_latency"
    assert patch_vllm_config.validate_and_update_hcu_config(config).deepep_auto


def test_engine_args_skip_list_covers_every_master_resolved_field():
    """The create-engine-config retainment check must skip exactly the
    fields the platform hook re-resolves from the environment
    (validate_and_update_hcu_config's updates dict, minus the env
    fields skipped conditionally while unresolved). A new
    master-gated field added to the updates dict without joining this
    skip list rejects every launch that flips it (f6399dc follow-up:
    k3_sp_moe launch failure).
    """
    source = (
        Path(patch_engine_args.__file__).read_text(encoding="utf-8")
    )
    match = re.search(
        r"if name in \((.*?)\) or", source, re.DOTALL
    )
    assert match is not None, "retainment skip list not found"
    skip_list = set(re.findall(r'"([a-z0-9_]+)"', match.group(1)))
    vllm_config_source = (
        Path(patch_vllm_config.__file__).read_text(encoding="utf-8")
    )
    updates_match = re.search(
        r"updates(?::[^=]+)? = \{(.*?)\n    \}", vllm_config_source, re.DOTALL
    )
    assert updates_match is not None, "updates dict not found"
    persisted = set(
        re.findall(r'"([a-z0-9_]+)":', updates_match.group(1))
    )
    assert persisted == {
        "fused_qwen3_rms_rope",
        "qwen4_exp_hc_sp",
        "k3_sp_moe",
        "vision_rope",
        "vision_bias",
        "qwen3_vl_mlp",
        "glm53_kda_cp_head_shard",
        "glm53_pcp_mtp_sync",
        "dp_int8_allgather",
    }
    assert skip_list == persisted - {
        "vision_rope", "vision_bias", "qwen3_vl_mlp",
        "glm53_kda_cp_head_shard", "glm53_pcp_mtp_sync",
    }


def _glm53_head_hash_config(pcp=8, speculative=False):
    from tests.runtime_patch.test_glm52_pcp_config import _make_pcp_config

    config = _make_pcp_config(
        architecture="Glm5NextForCausalLM", pcp=pcp, tp=1, hybrid=True,
        speculative=speculative,
    )
    config.additional_config = {"hcu": HcuFeatureConfig().to_dict()}
    config.compilation_config = _ValidationCompilation()
    # Cache-key policy is tested without admitting the unsupported PCP graph
    # capture path; hashing itself does not require compiling a model.
    config.model_config.enforce_eager = True
    config.model_config.hf_text_config = SimpleNamespace(linear_num_heads=64)
    config.scheduler_config = SimpleNamespace(max_num_batched_tokens=32768)
    return config


def test_glm53_kda_cp_head_mode_partitions_compilation_hash(monkeypatch):
    from vllm_hcu.v1.glm53_kda_cp_config import (
        KDA_CP_HEAD_ENV, KdaHeadParallelPlan, resolve_kda_head_parallel,
    )

    keys = []
    for value in ("0", "1", "0"):
        monkeypatch.setenv(KDA_CP_HEAD_ENV, value)
        config = _glm53_head_hash_config()
        feature = patch_vllm_config.validate_and_update_hcu_config(config)
        assert feature.glm53_kda_cp_head_shard is (value == "1")
        assert resolve_kda_head_parallel(config) == KdaHeadParallelPlan(
            "pcp" if value == "1" else "tp", 8 if value == "1" else 1,
        )
        keys.append(_vllm_hash(config.additional_config))
    assert keys[0] != keys[1]
    assert keys[0] == keys[2]


@pytest.mark.parametrize("architecture", [
    "Glm5NextForCausalLM", "Glm5NextForConditionalGeneration",
])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("sync_enabled", [False, True])
@pytest.mark.parametrize("draft_pcp", [1, 2, 8])
@pytest.mark.parametrize("worker_env", [None, "0", "invalid"])
def test_glm53_mtp_validation_does_not_mutate_target_head_mode(
    monkeypatch, architecture, enabled, sync_enabled, draft_pcp, worker_env,
):
    from vllm_hcu.v1.glm53_kda_cp_config import (
        KDA_CP_HEAD_ENV, kda_cp_head_size,
    )

    monkeypatch.setenv(KDA_CP_HEAD_ENV, str(int(enabled)))
    monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", str(int(sync_enabled)))
    target = _glm53_head_hash_config(speculative=True)
    target.model_config.architectures = [architecture]
    unrelated = {"keep": True}
    target.additional_config["unrelated"] = unrelated
    target_additional = target.additional_config
    patch_vllm_config.validate_and_update_hcu_config(target)
    assert target.additional_config is target_additional
    target_payload = copy.deepcopy(target_additional)
    target_hcu_payload = target_additional["hcu"]
    target_hash = _vllm_hash(target_additional)
    target_head_size = kda_cp_head_size(target)
    assert target_head_size == (8 if enabled else None)

    # Native with_hf_config()/replace() carries additional_config by reference.
    # The draft may use a different PCP width; ownership cannot depend on it.
    draft = copy.copy(target)
    draft.model_config = copy.copy(target.model_config)
    draft.model_config.architectures = ["Glm5NextMTPModel"]
    draft.parallel_config = copy.copy(target.parallel_config)
    draft.parallel_config.prefill_context_parallel_size = draft_pcp
    draft.compilation_config = _ValidationCompilation()
    assert draft.additional_config is target_additional
    if worker_env is None:
        monkeypatch.delenv(KDA_CP_HEAD_ENV)
        monkeypatch.delenv("VLLM_HCU_GLM53_PCP_MTP_SYNC")
    else:
        monkeypatch.setenv(KDA_CP_HEAD_ENV, worker_env)
        monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", worker_env)

    for _ in range(2):
        feature = patch_vllm_config.validate_and_update_hcu_config(draft)
        assert feature.glm53_kda_cp_head_shard is False
        assert feature.glm53_pcp_mtp_sync is False
        assert get_hcu_config(target).glm53_pcp_mtp_sync is sync_enabled
        assert get_hcu_config(target).glm53_kda_cp_head_shard is enabled
        assert target.additional_config is target_additional
        assert target_additional["hcu"] is target_hcu_payload
        assert target_additional == target_payload
        assert _vllm_hash(target_additional) == target_hash
        assert kda_cp_head_size(target) == target_head_size
        assert draft.additional_config is not target_additional
        assert draft.additional_config["unrelated"] is unrelated
        assert target.additional_config["unrelated"] is unrelated

    # A later target validation must still consume its frozen policy, not the
    # draft's effective False or a missing/opposite/invalid worker env value.
    patch_vllm_config.validate_and_update_hcu_config(target)
    assert get_hcu_config(target).glm53_kda_cp_head_shard is enabled
    assert get_hcu_config(target).glm53_pcp_mtp_sync is sync_enabled
    assert _vllm_hash(target.additional_config) == target_hash
    assert kda_cp_head_size(target) == target_head_size
    assert get_hcu_config(draft).glm53_kda_cp_head_shard is False
    assert get_hcu_config(draft).glm53_pcp_mtp_sync is False


@pytest.mark.parametrize("pcp", [1, 8])
def test_glm53_mtp_without_additional_config_keeps_head_mode_off(monkeypatch, pcp):
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", "1")
    draft = _glm53_head_hash_config(pcp=pcp)
    draft.model_config.architectures = ["Glm5NextMTPModel"]
    draft.additional_config = None
    feature = patch_vllm_config.validate_and_update_hcu_config(draft)
    assert feature.glm53_kda_cp_head_shard is False
    assert get_hcu_config(draft).glm53_kda_cp_head_shard is False


@pytest.mark.parametrize("scope", ["pcp1", "unrelated"])
def test_glm53_kda_cp_head_hash_uses_effective_mode(monkeypatch, scope):
    keys = []
    for value in ("0", "1"):
        monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", value)
        config = (_glm53_head_hash_config(pcp=1) if scope == "pcp1"
                  else _validation_config(HcuFeatureConfig()))
        feature = patch_vllm_config.validate_and_update_hcu_config(config)
        assert feature.glm53_kda_cp_head_shard is False
        keys.append(_vllm_hash(config.additional_config))
    assert keys[0] == keys[1]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("serialization", ["json", "pickle"])
def test_glm53_kda_cp_head_workers_keep_serialized_mode(
    monkeypatch, enabled, serialization,
):
    from vllm_hcu.v1.glm53_kda_cp_config import (
        KDA_CP_HEAD_ENV, kda_cp_head_size,
    )

    monkeypatch.setenv(KDA_CP_HEAD_ENV, str(int(enabled)))
    config = _glm53_head_hash_config()
    patch_vllm_config.validate_and_update_hcu_config(config)
    expected_hash = _vllm_hash(config.additional_config)
    if serialization == "json":
        config.additional_config = json.loads(json.dumps(config.additional_config))
    else:
        config.additional_config = pickle.loads(pickle.dumps(config.additional_config))
    # Workers may have no launch flag, an opposite flag, or even an invalid
    # unrelated local value. None may override the serialized graph policy.
    for worker_value in (None, str(int(not enabled)), "invalid"):
        if worker_value is None:
            monkeypatch.delenv(KDA_CP_HEAD_ENV, raising=False)
        else:
            monkeypatch.setenv(KDA_CP_HEAD_ENV, worker_value)
        assert kda_cp_head_size(config) == (8 if enabled else None)
        feature = patch_vllm_config.validate_and_update_hcu_config(config)
        assert feature.glm53_kda_cp_head_shard is enabled
        assert _vllm_hash(config.additional_config) == expected_hash


@pytest.mark.parametrize("enabled", [False, True])
def test_glm53_kda_cp_head_fresh_worker_without_launch_flag(monkeypatch, enabled):
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", str(int(enabled)))
    config = _glm53_head_hash_config()
    patch_vllm_config.validate_and_update_hcu_config(config)
    payload = repr(json.dumps(config.additional_config))
    result = _run_fresh_target(
        "import json, os; from types import SimpleNamespace; "
        "from vllm_hcu.v1.glm53_kda_cp_config import kda_cp_head_size; "
        "os.environ.pop('VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD', None); "
        "config=SimpleNamespace("
        f"additional_config=json.loads({payload}), "
        "parallel_config=SimpleNamespace(tensor_parallel_size=1, "
        "prefill_context_parallel_size=8, pipeline_parallel_size=1, "
        "data_parallel_size=1, decode_context_parallel_size=1), "
        "model_config=SimpleNamespace(hf_config=SimpleNamespace(linear_num_heads=64))); "
        f"assert kda_cp_head_size(config) == {8 if enabled else None!r}"
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("value", ["1", 1, "true", 0])
def test_glm53_kda_cp_head_sidecar_rejects_non_boolean(value):
    with pytest.raises(TypeError, match="glm53_kda_cp_head_shard.*bool or None"):
        HcuFeatureConfig.from_mapping({"glm53_kda_cp_head_shard": value})


def test_glm53_kda_cp_head_unresolved_config_rejects_invalid_env(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        patch_vllm_config.validate_and_update_hcu_config(_glm53_head_hash_config())


@pytest.mark.parametrize("head_enabled", ["0", "1"])
@pytest.mark.parametrize("launch_value, expected", [(None, True), ("0", False), ("1", True)])
def test_glm53_mtp_sync_resolves_once_independently_of_heads(
    monkeypatch, head_enabled, launch_value, expected,
):
    variable = "VLLM_HCU_GLM53_PCP_MTP_SYNC"
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", head_enabled)
    if launch_value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, launch_value)
    config = _glm53_head_hash_config(speculative=True)
    feature = patch_vllm_config.validate_and_update_hcu_config(config)
    assert feature.glm53_pcp_mtp_sync is expected
    frozen_hash = _vllm_hash(config.additional_config)
    for serialization in (json, pickle):
        worker = copy.copy(config)
        worker.additional_config = serialization.loads(serialization.dumps(config.additional_config))
        for worker_value in (None, "0", "1", "invalid"):
            if worker_value is None:
                monkeypatch.delenv(variable, raising=False)
            else:
                monkeypatch.setenv(variable, worker_value)
            assert patch_vllm_config.validate_and_update_hcu_config(worker).glm53_pcp_mtp_sync is expected
            assert _vllm_hash(worker.additional_config) == frozen_hash


@pytest.mark.parametrize("scope", ["pcp1", "unrelated", "no_mtp", "draft"])
def test_glm53_mtp_sync_ineffective_scope_ignores_local_environment(monkeypatch, scope):
    monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", "invalid")
    config = _glm53_head_hash_config(pcp=1 if scope == "pcp1" else 8,
                                    speculative=(scope != "no_mtp"))
    if scope == "unrelated":
        config = _validation_config(HcuFeatureConfig())
    elif scope == "draft":
        config.model_config.architectures = ["Glm5NextMTPModel"]
    assert patch_vllm_config.validate_and_update_hcu_config(config).glm53_pcp_mtp_sync is False


@pytest.mark.parametrize("value", ["true", "", "2"])
def test_glm53_mtp_sync_unresolved_config_rejects_invalid_launch_env(monkeypatch, value):
    monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", value)
    with pytest.raises(ValueError, match="VLLM_HCU_GLM53_PCP_MTP_SYNC must be 0 or 1"):
        patch_vllm_config.validate_and_update_hcu_config(_glm53_head_hash_config(speculative=True))


@pytest.mark.parametrize("value", ["1", 1, "true", 0])
def test_glm53_mtp_sync_sidecar_rejects_non_boolean(value):
    with pytest.raises(TypeError, match="glm53_pcp_mtp_sync.*bool or None"):
        HcuFeatureConfig.from_mapping({"glm53_pcp_mtp_sync": value})


def test_glm53_mtp_sync_mode_partitions_compilation_hash(monkeypatch):
    hashes = []
    for mode in ("0", "1", "0"):
        monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", mode)
        config = _glm53_head_hash_config(speculative=True)
        patch_vllm_config.validate_and_update_hcu_config(config)
        hashes.append(_vllm_hash(config.additional_config))
    assert hashes[0] == hashes[2] != hashes[1]


@pytest.mark.parametrize("name", ["glm53_kda_cp_head_shard", "glm53_pcp_mtp_sync"])
@pytest.mark.parametrize("requested", [None, False, True])
@pytest.mark.parametrize("scope", ["qwen3", "glm_pcp1", "glm_no_mtp", "glm_mtp"])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_engine_args_explicit_glm_flags_follow_effective_scope(
    monkeypatch, name, requested, scope, tp_size,
):
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", "1")
    monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", "1")
    module = _make_arg_utils_module()

    def create_engine_config(self, usage_context=None, headless=False):
        if scope == "qwen3":
            config = _validation_config(HcuFeatureConfig())
            config.model_config.architectures = ["Qwen3ForCausalLM"]
        else:
            config = _glm53_head_hash_config(
                pcp=1 if scope == "glm_pcp1" else 2,
                speculative=(scope == "glm_mtp"),
            )
        config.parallel_config.tensor_parallel_size = tp_size
        config.additional_config = copy.deepcopy(self.additional_config)
        patch_vllm_config.validate_and_update_hcu_config(config)
        return config

    module.EngineArgs.create_engine_config = create_engine_config
    patch_engine_args.apply_to_module(module)
    config = module.EngineArgs(additional_config={"hcu": {name: requested}}).create_engine_config()
    applicable = scope in ("glm_no_mtp", "glm_mtp") if name == "glm53_kda_cp_head_shard" else scope == "glm_mtp"
    expected = (True if requested is None else requested) if applicable else False
    assert getattr(get_hcu_config(config), name) is expected


@pytest.mark.parametrize("name", ["glm53_kda_cp_head_shard", "glm53_pcp_mtp_sync"])
def test_engine_args_still_rejects_dropped_applicable_glm_flag(name):
    module = _make_arg_utils_module()

    def create_engine_config(self, usage_context=None, headless=False):
        config = _glm53_head_hash_config(pcp=2, speculative=True)
        config.additional_config = copy.deepcopy(self.additional_config)
        patch_vllm_config.validate_and_update_hcu_config(config)
        set_hcu_config(config, get_hcu_config(config).with_updates(**{name: False}))
        return config

    module.EngineArgs.create_engine_config = create_engine_config
    patch_engine_args.apply_to_module(module)
    with pytest.raises(PatchCompatibilityError, match=f"did not retain.*{name}"):
        module.EngineArgs(additional_config={"hcu": {name: True}}).create_engine_config()


@pytest.mark.parametrize("head", ["0", "1"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("source", ["env", "sidecar"])
@pytest.mark.parametrize("attribute, value, message", [
    ("draft_sample_method", "probabilistic", "greedy draft sampling only"),
    ("enable_adaptive_verification", True, "does not cover adaptive verification"),
])
def test_glm53_mtp_sampling_contract_is_checked_during_engine_config(
    monkeypatch, head, enabled, source, attribute, value, message,
):
    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", head)
    monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", str(int(enabled)))
    config = _glm53_head_hash_config(pcp=2, speculative=True)
    setattr(config.speculative_config, attribute, value)
    if source == "sidecar":
        set_hcu_config(config, get_hcu_config(config).with_updates(glm53_pcp_mtp_sync=enabled))
        monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", "invalid")
    if enabled:
        with pytest.raises(ValueError, match=message):
            patch_vllm_config.validate_and_update_hcu_config(config)
    else:
        assert patch_vllm_config.validate_and_update_hcu_config(config).glm53_pcp_mtp_sync is False


@pytest.mark.parametrize("scope", ["pcp1", "no_mtp", "other_model", "mtp_draft"])
@pytest.mark.parametrize("head", [False, True])
@pytest.mark.parametrize("sync_enabled", [False, True])
@pytest.mark.parametrize("worker_env", [None, "0", "invalid"])
def test_rescoped_config_clone_preserves_frozen_glm53_target(
    monkeypatch, scope, head, sync_enabled, worker_env,
):
    from vllm_hcu.v1.glm53_kda_cp_config import kda_cp_head_size

    monkeypatch.setenv("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", str(int(head)))
    monkeypatch.setenv("VLLM_HCU_GLM53_PCP_MTP_SYNC", str(int(sync_enabled)))
    target = _glm53_head_hash_config(pcp=2, speculative=True)
    unrelated = {"keep": True}
    target.additional_config["unrelated"] = unrelated
    patch_vllm_config.validate_and_update_hcu_config(target)
    original = target.additional_config
    payload = copy.deepcopy(original)
    target_hash = _vllm_hash(original)
    target_heads = kda_cp_head_size(target)
    clone = copy.copy(target)
    clone.model_config = copy.copy(target.model_config)
    clone.parallel_config = copy.copy(target.parallel_config)
    clone.compilation_config = _ValidationCompilation()
    if scope in ("pcp1", "other_model"):
        clone.parallel_config.prefill_context_parallel_size = 1
    if scope == "other_model":
        clone.model_config.architectures = ["Qwen3ForCausalLM"]
    elif scope == "mtp_draft":
        clone.model_config.architectures = ["Glm5NextMTPModel"]
    elif scope == "no_mtp":
        clone.speculative_config = None
    for name in ("VLLM_HCU_GLM53_KDA_CP_HEAD_SHARD", "VLLM_HCU_GLM53_PCP_MTP_SYNC"):
        if worker_env is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, worker_env)
    assert clone.additional_config is original
    expected_head = head if scope == "no_mtp" else False
    for _ in range(2):
        feature = patch_vllm_config.validate_and_update_hcu_config(clone)
        assert feature.glm53_kda_cp_head_shard is expected_head
        assert feature.glm53_pcp_mtp_sync is False
        assert target.additional_config is original
        assert original == payload
        assert get_hcu_config(target).glm53_kda_cp_head_shard is head
        assert get_hcu_config(target).glm53_pcp_mtp_sync is sync_enabled
        assert _vllm_hash(original) == target_hash
        assert kda_cp_head_size(target) == target_heads
        assert clone.additional_config["unrelated"] is unrelated


@pytest.mark.parametrize("family", ["glm53_pcp", "dspark"])
@pytest.mark.parametrize("phase", [None, False, True])
def test_phase_opt_in_preserves_shared_config(family, phase):
    if family == "glm53_pcp":
        config = _glm53_head_hash_config()
    else:
        config = _validation_config(HcuFeatureConfig())
        config.model_config.architectures = ["DeepseekV4ForCausalLM"]
        config.speculative_config = SimpleNamespace(method="dspark")
    shared = config.additional_config
    if phase is None:
        shared["hcu"].pop("qwen3_vl_phase_gemm")
    else:
        shared["hcu"]["qwen3_vl_phase_gemm"] = phase
    patch_vllm_config.validate_and_update_hcu_config(config)
    assert (config.additional_config is shared) is (phase is not True)
