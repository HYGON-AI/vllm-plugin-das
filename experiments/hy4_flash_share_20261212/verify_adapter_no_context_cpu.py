"""Exercise the actual baseline/candidate detection functions without GPUs.

This checks Python startup policy using dependency injection. It does not
qualify HIP metadata behavior or demonstrate a GPU performance improvement.
"""

import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from prepare_adapter_no_context import candidate


@dataclass(frozen=True)
class Detection:
    detected: bool
    architecture: str | None
    reason: str


def load_detection(source):
    tree = ast.parse(source)
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "detect_hcu")
    supported = next(n for n in tree.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "SUPPORTED_HCU_ARCHES"
                             for t in n.targets))
    namespace = {"HcuDetection": Detection, "_has_hygon_pci_device": lambda: True}
    exec(compile(ast.Module(body=[supported, function], type_ignores=[]),
                 "<audited-adapter-detection>", "exec"), namespace)
    return namespace["detect_hcu"], namespace


def verify(source):
    original, _ = load_detection(source)
    changed, namespace = load_detection(candidate(source))
    calls = []
    torch = ModuleType("torch")
    torch.version = SimpleNamespace(hip="7.1")

    def forbidden_properties(device):
        calls.append(("torch_properties", device))
        raise RuntimeError("would initialize Torch GPU0 before device selection")

    torch.cuda = SimpleNamespace(is_available=lambda: True,
                                 get_device_properties=forbidden_properties)
    metadata = ModuleType("hcu_adapter.infra.hip_metadata")

    def architecture(device):
        calls.append(("hip_metadata", device))
        return "gfx938:sramecc+:xnack-"

    metadata.architecture = architecture
    modules = {"torch": torch, "hcu_adapter": ModuleType("hcu_adapter"),
               "hcu_adapter.infra": ModuleType("hcu_adapter.infra"),
               "hcu_adapter.infra.hip_metadata": metadata}
    checks = []
    with patch.dict(sys.modules, modules):
        result = original()
        assert not result.detected and calls == [("torch_properties", 0)]
        checks.append("baseline_reproduces_early_default_device_property_query")
        calls.clear()
        result = changed()
        assert result == Detection(True, "gfx938", "")
        assert calls == [("hip_metadata", 0)]
        checks.append("candidate_default_probe_uses_context_free_metadata_reader")

        calls.clear()
        result = changed(torch)
        assert not result.detected and calls == [("torch_properties", 0)]
        checks.append("explicit_torch_dependency_injection_is_unchanged")

        calls.clear()
        namespace["_has_hygon_pci_device"] = lambda: False
        assert not changed().detected and not calls
        checks.append("non_hygon_host_does_not_query_metadata")
        namespace["_has_hygon_pci_device"] = lambda: True

        torch.version.hip = None
        assert not changed().detected and not calls
        checks.append("non_hip_torch_is_rejected_before_metadata")
        torch.version.hip = "7.1"
        torch.cuda.is_available = lambda: False
        assert not changed().detected and not calls
        checks.append("unavailable_device_is_rejected_before_metadata")
        torch.cuda.is_available = lambda: True

        metadata.architecture = lambda device: "gfx999"
        result = changed()
        assert not result.detected and result.architecture == "gfx999" and not calls
        checks.append("unsupported_architecture_remains_rejected")

        def unavailable_metadata(device):
            raise RuntimeError("metadata unavailable")

        metadata.architecture = unavailable_metadata
        result = changed()
        assert not result.detected and "metadata unavailable" in result.reason and not calls
        checks.append("metadata_failure_does_not_fall_back_to_torch_initialization")

        torch.cuda.get_device_properties = lambda device: SimpleNamespace(gcnArchName="gfx936")
        result = changed(torch)
        assert result == Detection(True, "gfx936", "")
        checks.append("explicit_injected_supported_device_still_works")

    try:
        candidate(source + "\n# unrelated source drift\n")
    except ValueError:
        checks.append("different_adapter_source_is_rejected")
    else:
        raise AssertionError("Different Adapter source was accepted")
    return {"passed": True, "checks": checks, "gpu_execution": False,
            "scope": "Python detection policy only; hardware/performance validation pending"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    result = verify(args.source.read_text())
    output = json.dumps(result, indent=2) + "\n"
    if args.result:
        args.result.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
