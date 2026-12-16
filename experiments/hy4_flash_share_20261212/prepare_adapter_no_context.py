"""Prepare an offline Adapter candidate; never modify an installed package.

The default platform probe runs before worker device selection. Querying Torch
properties there initializes its default device. The pinned Adapter already
provides a HIP metadata reader which avoids creating a Torch device context.
Keep the explicit torch_module injection path unchanged for existing callers.
"""

import argparse
import difflib
import hashlib
from pathlib import Path


BASE_SHA256 = "12076ec7129e2e47b52686244c41340f01275eee339ea06a09dc0a0f86cd4810"
OLD_ENTRY = '''    if torch_module is None:
        if not _has_hygon_pci_device():'''
NEW_ENTRY = '''    runtime_probe = torch_module is None
    if runtime_probe:
        if not _has_hygon_pci_device():'''
OLD_QUERY = '''        properties = accelerator.get_device_properties(0)
        architecture = str(properties.gcnArchName).strip().split(":", 1)[0]'''
NEW_QUERY = '''        if runtime_probe:
            # Platform discovery precedes worker set_device(). Avoid creating
            # a default GPU0 context in every API/EngineCore/worker process.
            # The Adapter's reader maps the visible HIP ordinal through PCI.
            from hcu_adapter.infra.hip_metadata import architecture as hip_architecture

            architecture = str(hip_architecture(0)).strip().split(":", 1)[0]
        else:
            # Preserve the public dependency-injection path for existing
            # callers and tests which supply their own Torch-like module.
            properties = accelerator.get_device_properties(0)
            architecture = str(properties.gcnArchName).strip().split(":", 1)[0]'''


def candidate(source: str) -> str:
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != BASE_SHA256:
        raise ValueError(f"Adapter source differs from audited baseline: {digest}")
    if source.count(OLD_ENTRY) != 1 or source.count(OLD_QUERY) != 1:
        raise ValueError("Audited Adapter detection seams changed")
    return source.replace(OLD_ENTRY, NEW_ENTRY, 1).replace(OLD_QUERY, NEW_QUERY, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Output must be a separate candidate file")
    original = args.source.read_text()
    changed = candidate(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(changed)
    if args.patch:
        args.patch.write_text("".join(difflib.unified_diff(
            original.splitlines(keepends=True), changed.splitlines(keepends=True),
            fromfile="a/hcu_adapter/bridges/vllm.py",
            tofile="b/hcu_adapter/bridges/vllm.py",
        )))
    print("Prepared offline candidate", hashlib.sha256(changed.encode()).hexdigest())


if __name__ == "__main__":
    main()
