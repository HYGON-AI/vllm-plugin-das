# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Deployment artifacts and startup options for the admitted MiniMax path."""
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class RuntimeArtifacts:
    msa_extension_dir: str | None = None
    msa_stage2_receipt: str | None = None
    dataset_manifest: str | None = None
    loading_receipts: str | None = None
    ready_manifest: str | None = None
    consumer_receipts: str | None = None
    msa_backend: str | None = None
    prefill_expert_alignment: int = 256

    def __post_init__(self):
        if (type(self.prefill_expert_alignment) is not int
                or self.prefill_expert_alignment not in (128, 256)):
            raise ValueError("prefill_expert_alignment must be 128 or 256")
        if self.msa_backend is not None:
            if self.msa_backend != "flash_mla_paged":
                raise ValueError("unknown MiniMax msa_backend")
            if self.msa_extension_dir or self.msa_stage2_receipt:
                raise ValueError("flash_mla_paged cannot mix wheel and external MSA artifacts")

    @property
    def uses_native_msa(self):
        return self.msa_extension_dir is not None or self.msa_backend is not None

    def require(self, name):
        value = getattr(self, name)
        if value is None:
            raise ValueError(f'additional_config.minimax31.{name} is required')
        return value


def artifacts(config=None):
    if config is None:
        from vllm.config import get_current_vllm_config
        config = get_current_vllm_config()
    additional = getattr(config, 'additional_config', None)
    if additional is None:
        additional = {}
    if not isinstance(additional, dict):
        raise ValueError('additional_config must be an object')
    value = additional.get('minimax31', {})
    allowed = {f.name for f in fields(RuntimeArtifacts)}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('unknown MiniMax deployment artifact option')
    if any(not isinstance(v, str) or not v.strip() for k, v in value.items()
           if k != "prefill_expert_alignment"):
        raise ValueError('MiniMax deployment artifact paths must be nonempty strings')
    return RuntimeArtifacts(**value)


@dataclass(frozen=True)
class DecodeOptions:
    shared_expert_schedule: str = "auto"
    shared_w8a8_fused: bool = False
    hipc_verify_tuned: bool = True
    lightop_moe_tuned: bool = False

    def __post_init__(self):
        if self.shared_expert_schedule not in ("auto", "stock", "combine", "dual_window", "aux"):
            raise ValueError("unknown MiniMax decode shared_expert_schedule")
        for name in ("shared_w8a8_fused", "hipc_verify_tuned", "lightop_moe_tuned"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"MiniMax decode {name} must be a boolean")
        if self.shared_w8a8_fused and self.shared_expert_schedule == "stock":
            raise ValueError("MiniMax shared W8A8 fusion requires a shared overlap schedule")


def decode_options(config):
    additional = getattr(config, "additional_config", None)
    if additional is None:
        additional = {}
    if not isinstance(additional, dict):
        raise ValueError("additional_config must be an object")
    value = additional.get("minimax31_decode", {})
    if not isinstance(value, dict) or set(value) - {field.name for field in fields(DecodeOptions)}:
        raise ValueError("unknown MiniMax decode option")
    return DecodeOptions(**value)
