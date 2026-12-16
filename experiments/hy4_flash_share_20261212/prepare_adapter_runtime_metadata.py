"""Prepare the three-file startup-metadata candidate in a separate tree."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

from prepare_adapter_no_context import candidate as bridge_candidate


def prepare(source, output):
    originals = {name: (source / name).read_text() for name in (
        'bridges/vllm.py', 'infra/hip_metadata.py', 'infra/lightop_metadata.py')}
    for name, expected in {
        'infra/hip_metadata.py': 'b405590149093dfbdf3a31099bf75cd7f937d18cdd5f37bde7a7ba400afbbb01',
        'infra/lightop_metadata.py': '0f766a57b7f9a00be2ab9b65da076b2e628a82d0bd7113591996bf027310ceff',
    }.items():
        if hashlib.sha256(originals[name].encode()).hexdigest() != expected:
            raise ValueError('Adapter metadata source differs from audited baseline: ' + name)
    changed = dict(originals)
    changed['bridges/vllm.py'] = bridge_candidate(originals['bridges/vllm.py'])
    anchor = '''        _require_vllm_hip_runtime_abi()
        from hcu_adapter.bridges.vllm_fp8 import install as install_fp8_fallback'''
    replacement = '''        _require_vllm_hip_runtime_abi()
        # Vendor imports precede worker device binding in API/EngineCore and
        # spawned workers. Use the Adapter's existing metadata import seam.
        from hcu_adapter.infra.lightop_metadata import install as install_metadata

        install_metadata()
        from hcu_adapter.bridges.vllm_fp8 import install as install_fp8_fallback'''
    if changed['bridges/vllm.py'].count(anchor) != 1:
        raise ValueError('Adapter runtime initialization anchor changed')
    changed['bridges/vllm.py'] = changed['bridges/vllm.py'].replace(anchor, replacement, 1)

    helper_anchor = '\ndef total_memory(device=None):'
    if changed['infra/hip_metadata.py'].count(helper_anchor) != 1:
        raise ValueError('HIP metadata helper anchor changed')
    changed['infra/hip_metadata.py'] = changed['infra/hip_metadata.py'].replace(
        helper_anchor, '\ndef device_name(device=None):\n'
        '    """Match Torch device names without initializing a default context."""\n'
        '    import torch\n\n'
        '    if torch.cuda.is_initialized():\n'
        '        return torch.cuda.get_device_name(device)\n'
        '    return device_properties(device).name\n\n' + helper_anchor, 1)
    current_anchor = 'def current_device():\n    runtime = _runtime()'
    if changed['infra/hip_metadata.py'].count(current_anchor) != 1:
        raise ValueError('HIP current-device helper anchor changed')
    changed['infra/hip_metadata.py'] = changed['infra/hip_metadata.py'].replace(
        current_anchor, 'def current_device():\n'
        '    import torch\n\n'
        '    # Runtime/compiled calls retain Torch device-query semantics.\n'
        '    # ctypes is only needed before the worker initializes Torch.\n'
        '    if torch.cuda.is_initialized():\n'
        '        return torch.cuda.current_device()\n'
        '    runtime = _runtime()', 1)

    targets_anchor = '    "lightop.envs",'
    call_anchor = '            "torch.cuda.get_device_capability": "compute_capability",'
    metadata = changed['infra/lightop_metadata.py']
    if metadata.count(targets_anchor) != 1 or metadata.count(call_anchor) != 1:
        raise ValueError('Metadata import audit anchors changed')
    metadata = metadata.replace(targets_anchor,
        '    "aiter.ops.tilelang.sparse_mla_fwd",\n'
        '    "aiter.ops.tilelang.fp8_index",\n'
        '    "aiter.ops.tilelang.mhc.post_kernel",\n'
        '    "aiter.ops.tilelang.mhc.pre_big_fuse",\n'
        '    "aiter.fused_moe_c",\n' + targets_anchor, 1)
    metadata = metadata.replace(targets_anchor,
        '    "boltops.utility.arch_info",\n' + targets_anchor, 1)
    metadata = metadata.replace(call_anchor, call_anchor + '\n'
        '            "torch.cuda.get_device_name": "device_name",', 1)
    changed['infra/lightop_metadata.py'] = metadata

    manifest = {}
    for name, text in changed.items():
        dst = output / name
        if dst.resolve() == (source / name).resolve():
            raise ValueError('Candidate output must be separate from the source')
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
        manifest['hcu_adapter/' + name] = {
            'before': hashlib.sha256(originals[name].encode()).hexdigest(),
            'after': hashlib.sha256(text.encode()).hexdigest(),
        }
    return originals, changed, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--patch', type=Path)
    args = parser.parse_args()
    original, changed, manifest = prepare(args.source_root, args.output_root)
    args.manifest.write_text(json.dumps(manifest, indent=2) + '\n')
    if args.patch:
        lines = []
        for name in changed:
            lines.extend(difflib.unified_diff(original[name].splitlines(keepends=True),
                changed[name].splitlines(keepends=True), fromfile='a/hcu_adapter/' + name,
                tofile='b/hcu_adapter/' + name))
        args.patch.write_text(''.join(lines))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
