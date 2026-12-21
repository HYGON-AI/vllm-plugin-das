# SPDX-License-Identifier: Apache-2.0
"""Exercise Core and Adapter registries in a fresh process, without user opt-ins."""

import os
from pathlib import Path
import subprocess
import sys


def test_standard_serve_registration_without_requirements():
    env = os.environ.copy()
    env.pop("HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES", None)
    env.pop("HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS", None)
    project = Path(__file__).resolve().parents[2] / "adapter_extension/pyproject.toml"
    subprocess.run([sys.executable, "-c", """
from importlib.metadata import EntryPoint
from pathlib import Path
import sys
import tomllib

from hcu_adapter.extensions import ExtensionContext, ExtensionStatus, activate_extensions
from vllm.model_executor import model_loader
from vllm.model_executor.layers import quantization
from vllm.model_executor.model_loader.weight_cache import daemon
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)

entries = tomllib.loads(Path(sys.argv[1]).read_text())["project"]["entry-points"][
    "hcu_adapter.extensions"
]
names = {
    "das_hcu_qwen3_channel_fp8", "das_hcu_qwen4_channel_fp8",
    "das_hcu_mimo_channel_int8",
    "das_hcu_glm53_channel_int4",
    "das_hcu_qwen3_channel_int8", "das_hcu_qwen4_channel_int8",
    "das_hcu_qwen25_vl_channel_int8", "das_hcu_aiter_ep4",
}
points = [EntryPoint(name, entries[name], "hcu_adapter.extensions") for name in names]
loader = model_loader._LOAD_FORMAT_TO_MODEL_LOADER["ipc_cache"]
target = daemon._run_daemon
ctx = ExtensionContext("0.0.1", "0.33.0")
for _ in range(2):
    reports = activate_extensions(ctx, entry_points=points)
    assert len(reports) == len(points)
    for report in reports:
        assert report.status is ExtensionStatus.ACTIVE, report

assert model_loader._LOAD_FORMAT_TO_MODEL_LOADER["ipc_cache"] is loader
assert daemon._run_daemon is target
assert type(UnquantizedFusedMoEMethod.__new__(UnquantizedFusedMoEMethod)) is not UnquantizedFusedMoEMethod
for point in points:
    if point.name == "das_hcu_aiter_ep4":
        continue
    method = sys.modules[point.module].QUANTIZATION
    assert quantization.QUANTIZATION_METHODS.count(method) == 1
    config = quantization.get_quantization_config(method)
    assert config.get_name() == method
    assert config.override_quantization_method({}, None, hf_config=None) is None
""", str(project)], env=env, check=True)
