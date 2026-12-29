# SPDX-License-Identifier: Apache-2.0
"""Reconstruct just the HY4 host plugin. Never import vLLM, torch or a GPU library."""
import argparse
import hashlib
import importlib.util
import json

from pathlib import Path
import struct
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PACKAGE = Path('hcu_vllm_das')
MODEL = PACKAGE / 'models/hy_v4_flash'
TOKEN_BASE = Path('experiments/hy4_flash_trace_20261216/pdbench127/token_ids')
TOKEN_FILES = {
    '_hy4_ids.c': '580002cd68e87745e1cd880298904f82c1e0f4c5bc36b0407619558dde70d40c',
    'build.py': '2110fc59d44797be089d60eb8830278b79aab4a8629e150cc66a88199b770b54',
}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def checked(root, rel, expected):
    p = root / rel
    if not p.resolve().is_relative_to(root) or p.resolve() != p or not p.is_file():
        raise ValueError(f'Not a regular, local file: {p}')
    data = p.read_bytes()
    if digest(data) != expected:
        raise ValueError(f'Source mismatch: {p}')
    if p.suffix == '.py':
        compile(data, str(rel), 'exec', dont_inherit=True)
    return data

def manifest():
    m = json.loads((HERE / 'source.json').read_text())
    if m['schema'] != 1 or m['total'] != 401:
        raise ValueError('Unexpected manifest')
    unchanged, overlay = m['unchanged'], m['overlay']
    if set(unchanged) & set(overlay) or len(unchanged) + len(overlay) != m['total']:
        raise ValueError('Duplicate or incomplete sources')
    for name in (*unchanged, *overlay):
        p = Path(name)
        if PACKAGE not in p.parents or '..' in p.parts or p.suffix not in {'.py','.cpp','.cu'}:
            raise ValueError(f'Unexpected source path: {p}')
    return m

def extension_path(out):
    return out / MODEL / ('_hy4_ids' + sysconfig.get_config_var('EXT_SUFFIX'))

def verify(out, m, native):
    if not out.is_dir() or out.is_symlink():
        raise ValueError(f'Expected a real directory: {out}')
    expected = {**m['unchanged'], **m['overlay']}
    for name, sha in expected.items():
        checked(out, name, sha)
    files = {p.relative_to(out).as_posix() for p in out.rglob('*')
             if (p.is_file() or p.is_symlink()) and '__pycache__' not in p.parts}
    extras = files - expected.keys()
    if native:
        ext = extension_path(out)
        if ext.is_symlink() or not ext.is_file():
            raise ValueError('Missing local CPython helper')
        extras.discard(ext.relative_to(out).as_posix())
        # Import by filename to avoid loading the model package or torch.
        spec = importlib.util.spec_from_file_location('_hy4_ids', ext)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        values = [0, 17, 255, 196608, 2147483647]
        if helper.pack(values) != struct.pack('=5i', *values):
            raise ValueError('int32 contents differ')
        if any(helper.pack([v]) is not None for v in (-1, 1 << 31, 1.5, True, None)):
            raise ValueError('Unexpected token coercion')
        print(f'{ext.name}: int32 pack and fallback checks passed')
    if extras:
        raise ValueError(f'Unexpected overlay files: {sorted(extras)}')
    print(f'Verified {len(expected)} plugin sources ({len(m["overlay"])} replacements and additions)')

def build(repo, out, m, native):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Choose a fresh output: {out}')
    src = repo / 'adapter_extension/src'
    if src in out.parents or HERE == out or HERE in out.parents:
        raise ValueError('Output must be separate from the source tree and overlay')
    token = repo / TOKEN_BASE
    if native:
        for name, sha in TOKEN_FILES.items():
            checked(token, name, sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.hy4-host-') as directory:
        temp = Path(directory) / 'src'
        for key, base in [('unchanged', src), ('overlay', HERE / 'overlay')]:
            for rel, sha in m[key].items():
                dest = temp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(checked(base, rel, sha))
        if native:
            subprocess.run([sys.executable, '-B', str(token / 'build.py'), str(temp / MODEL)], check=True)
        verify(temp, m, native)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        temp.rename(out)
    print(f'Built isolated source tree at {out}')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['build', 'source-only', 'verify', 'verify-source'])
    p.add_argument('--repo', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if not args.out or not args.repo:
        p.error('Pass a repository root and a separate output directory.')
    repo = Path(args.repo).resolve(strict=True)
    dest = Path(args.out).expanduser()
    if dest.is_symlink():
        p.error('Symlink output is not supported.')
    out = dest.resolve()
    data = manifest()
    native = args.action in {'build', 'verify'}
    if native and sys.version_info[:2] != (3, 12):
        print('This Python ABI is useful for CPU checks only. The measured runtime uses CPython 3.12.',
              file=sys.stderr)
    if args.action in {'build', 'source-only'}:
        build(repo, out, data, native)
    else:
        verify(out, data, native)

if __name__ == '__main__':
    main()
