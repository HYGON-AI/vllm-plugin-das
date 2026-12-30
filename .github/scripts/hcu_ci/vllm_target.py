# SPDX-License-Identifier: Apache-2.0
"""Read the checkout's reviewed Core target without importing the Plugin."""
import ast
from pathlib import Path
import re
import sys


METADATA = (Path(__file__).resolve().parents[3]
            / 'adapter_extension/src/hcu_vllm_das/version.py')


def read_target(path=METADATA):
    values = {}
    for node in ast.parse(path.read_bytes()).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in ('TARGET_VLLM_RELEASE', 'VLLM_UPSTREAM_COMMIT'):
                if target.id in values:
                    raise ValueError('duplicate vLLM target metadata')
                values[target.id] = ast.literal_eval(node.value)
    release = values.get('TARGET_VLLM_RELEASE')
    commit = values.get('VLLM_UPSTREAM_COMMIT')
    if (not isinstance(release, tuple) or len(release) != 3
            or any(type(v) is not int or v < 0 for v in release)
            or not isinstance(commit, str) or not re.fullmatch(r'[a-f0-9]{40}', commit)):
        raise ValueError('expected vLLM release tuple and full reviewed upstream SHA')
    return '.'.join(map(str, release)), commit


def release_key(release):
    """Keep existing major/minor identifiers and include a nonzero patch."""
    if not re.fullmatch(r'v[0-9]+[.][0-9]+[.][0-9]+', release):
        raise ValueError('expected the complete vLLM release')
    return release.removesuffix('.0').replace('.', '')


def release_map(release):
    return Path(__file__).resolve().parents[2] / 'configs' / f'hcu-test-map-{release_key(release)}.json'


if __name__ == '__main__':
    version, commit = read_target()
    if sys.argv[1:] == ['--commit']:
        print(commit)
    elif not sys.argv[1:]:
        print('v' + version)
    else:
        raise SystemExit('usage: vllm_target.py [--commit]')
