# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM HCU plugin
"""Capture full checkpoint bytes and the actual published INT8 provider identity.

Run before serving, then --verify the receipt after evaluation in the same
source-bound environment. A later snapshot cannot authenticate an older score.
All output asset labels are relative; input directory paths are never emitted.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import version


def digest_file(path):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        after = os.fstat(stream.fileno())
    stamp = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    # Windows path.stat() may expose creation time as ctime, whereas fstat()
    # reports change time. Reopen the path just as the INT8 provider does.
    if os.name == 'nt':
        with path.open('rb') as current:
            path_stat = os.fstat(current.fileno())
    else:
        path_stat = path.stat()
    if stamp(before) != stamp(after) or stamp(after) != stamp(path_stat):
        raise RuntimeError('Asset changed during capture: ' + path.name)
    return dict(size=after.st_size, sha256=digest)


def checkpoint_identity(root):
    root = Path(root)
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix in
                   {'.safetensors', '.json', '.py', '.jinja', '.model', '.txt', '.tiktoken'})
    if not (root / 'config.json').is_file():
        raise ValueError('Missing model config')
    indexes = [p for p in files if p.name.endswith('.safetensors.index.json')]
    if len(indexes) != 1:
        raise ValueError('Expected one safetensors shard index')
    index = json.loads(indexes[0].read_text())
    shards = set(index['weight_map'].values())
    if any(Path(name).name != name for name in shards):
        raise ValueError('Shard names must be relative basenames')
    found = {p.name for p in files if p.suffix == '.safetensors'}
    if not shards or shards != found:
        raise ValueError('Missing or unindexed checkpoint shard')
    assets = {p.name: digest_file(p) for p in files}
    payload = json.dumps(assets, sort_keys=True, separators=(',', ':')).encode()
    return dict(manifest_sha256=hashlib.sha256(payload).hexdigest(), assets=assets,
                scope='All top-level weights, model/tokenizer configs and code; excludes documentation/media/cache')


def provider_identity():
    # Use production publication to bind selected config, native modules and ASM
    # objects, rather than inferring execution identity from a version string.
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    hcu_runtime_plugin()
    from hcu_vllm_das.int8_activation import compile_factor
    return dict(aiter_version=version('aiter'), published_identity=compile_factor())


def verify_identity(expected, actual):
    if expected != actual:
        raise ValueError('Checkpoint or provider identity changed; do not accept this run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--provider-only', action='store_true')
    args = parser.parse_args()
    if not args.provider_only and args.model is None:
        parser.error('--model is required')
    # Full capture reads every shard. Do not substitute stat metadata or index
    # hashes for weight-content hashes.
    receipt = dict(provider=provider_identity())
    if not args.provider_only:
        receipt['checkpoint'] = checkpoint_identity(args.model)
    if args.verify:
        verify_identity(json.loads(args.verify.read_text()), receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print('IDENTITY_VERIFIED' if args.verify else 'IDENTITY_CAPTURED')
    print('This snapshot does not retroactively bind a historical score.')


if __name__ == '__main__':
    main()
