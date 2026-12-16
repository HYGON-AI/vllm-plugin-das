"""Check the candidate with real Torch imports in a device-free container.

Only the HIP metadata answer is injected. GPU access and Torch lazy
initialization are forbidden. This is startup-policy validation, not a HIP or
performance test.
"""

import argparse
import ast
import json
from pathlib import Path
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    if Path("/dev/kfd").exists() or Path("/dev/dri").exists():
        raise RuntimeError("Offline audit must not receive GPU devices")

    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("Torch was initialized before the offline guard")
    attempts = []

    def reject(*_args, **_kwargs):
        attempts.append("".join(traceback.format_stack(limit=12)))
        raise RuntimeError("OFFLINE_AUDIT_BLOCKED_TORCH_LAZY_INIT")

    torch.cuda._lazy_init = reject
    torch.cuda.is_available = lambda: True
    from hcu_adapter.bridges import vllm as bridge
    from hcu_adapter.infra import hip_metadata

    bridge._has_hygon_pci_device = lambda: True
    metadata_calls = []

    def architecture(device):
        metadata_calls.append(device)
        return "gfx938"

    hip_metadata.architecture = architecture
    baseline_tree = ast.parse(args.baseline.read_text())
    baseline_function = next(n for n in baseline_tree.body
                             if isinstance(n, ast.FunctionDef) and n.name == "detect_hcu")
    baseline_namespace = dict(bridge.__dict__)
    exec(compile(ast.Module(body=[baseline_function], type_ignores=[]),
                 str(args.baseline), "exec"), baseline_namespace)
    baseline = baseline_namespace["detect_hcu"]()
    baseline_attempts = list(attempts)
    assert not baseline.detected and baseline_attempts
    attempts.clear()

    result = bridge.detect_hcu()
    assert result.detected and result.architecture == "gfx938"
    assert metadata_calls == [0] and not attempts
    selected = bridge.hcu_platform_plugin()
    assert selected == "hcu_adapter.bridges.vllm.HcuPlatform"
    assert not attempts and not torch.cuda.is_initialized()
    print(json.dumps({
        "passed": True,
        "torch_version": torch.__version__,
        "gpu_devices_present": False,
        "hip_metadata_answer_injected": True,
        "baseline_blocked_lazy_init_stacks": baseline_attempts,
        "candidate_lazy_init_attempts": attempts,
        "candidate_platform": selected,
        "cuda_initialized": torch.cuda.is_initialized(),
        "scope": "Actual Adapter/Torch startup policy; GPU/performance validation pending",
    }, indent=2))


if __name__ == "__main__":
    main()
