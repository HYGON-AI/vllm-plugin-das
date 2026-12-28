# SPDX-License-Identifier: Apache-2.0
"""Offline identity check for the measured packed RPC profile, no device access."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys

VERSIONS = {
    'vllm': '0.33.0+dtk2610.torch2130.2611101131.g7364da',
    'torch': '2.13.0+dtk2610.2611271203.ga917fe',
    'hcu_adapter': '0.5.22+dtk2610.torch2130.2611291110.gd2eaeb',
    'lightop': '0.6.0+dtk2610.torch2130.2611302020.gecd21d',
    'deepgemm': '2.1.0+dtk2610.torch2130.2612181344.g00880b',
    'flash_mla': '1.2.0+dtk2610.torch2130.2612221459.g52f346',
}
# These are checksums, not vendored dependencies.
PACKAGES = {
    'hcu_adapter/bridges/vllm.py': '67ac1ff50d3220a1e8302ae7dca379dca1dcc50a93e1d529b108d79a42e3207a',
    'hcu_adapter/bridges/vllm_sparse_flashmla.py': 'f945b21d7a004173d4839680c4b4fc37105d515ec17f721027c7ccc042e889a6',
    'hcu_adapter/infra/hip_metadata.py': 'edc2061149857fb11b15d2481f4556cf86e8d759f6ce4e948f5f5462a337f6e4',
    'hcu_adapter/infra/lightop_metadata.py': 'd6e848d7aac162c48479fec1c36323f0bd98148b6881b329d163dd09ac1b90bc',
    'vllm/v1/attention/ops/pcp.py': '1478644dbdfabd1e0e597eb4fc2fa11f7a20b11e7fe6ba1428a72f6a10a695b5',
    'vllm/v1/worker/gpu/cudagraph_utils.py': '3d0d295f7a1ec6fb1e1e4a9d49ca13f3a1c6e8ca30ea8ac735f2fae9e48bea52',
    'vllm/v1/worker/gpu/model_runner.py': 'e5d722a7d3a27730669b8e4d682cfb21cdfc3e4e70d115fa8195501866c8b42c',
    'vllm/v1/worker/gpu/pcp_manager.py': '64cfcfc2f037a8ba7b253fbd633ada70179cf12a7d6df8f79558c76a981469f7',
    'vllm/v1/worker/utils.py': '032ded49fc6cfc9f6263e7593f0d2266bf22998fe739f0a9eb7b3d013cebc1ef',
    'deepgemm/mega/_C.cpython-312-x86_64-linux-gnu.so': 'f90827e69eedf82b92d6f18695b4e6dce81f645f682d31e06e7df01ae3ba459c',
    'deepgemm/op.cpython-312-x86_64-linux-gnu.so': '15d5e05371810c2ae2af0d50d6e4590fe7adbec4fd4b0c2ad0b0b6150bd0e8a2',
    'flash_mla/cuda.cpython-312-x86_64-linux-gnu.so': 'ac847969bbb669c5ea66541bcc59766a4e364813df4722a958be0b3b7397aa1d',
    'lightop.libs/libhipblas-93651217.so.3.2': 'b258fa9f2f33723d690e5eeb3fb9bc33d13cf159a9887f97c05e06201314a7bc',
    'lightop.libs/librocblas-9936c661.so.5.2': 'a1008b0113fb468f4e3f9cb15f192ce0282668012e196bbb2b199003267466b1',
    'lightop/op.cpython-312-x86_64-linux-gnu.so': '354307a35b17cc23946936bf77b346cbbedd5b871419d1616c2dbe6e4cc3caca',
}
# External artifacts specific to the packedrpc configuration, after staging.
EXTERNAL = {
    'HCU_HY4_FLASH_DSA_RESIDENT32_LIBRARY': 'b7c03c0665df3e9727e7e43761e675b9e5d7d2432b2bf6c1447725e41cff1a7c',
    'HCU_HY4_FLASH_SWA_RESIDENT512_LIBRARY': '837bf084b9681f1c9431b082dccbc407e882bc579b7c20436f8d34dd0307040e',
    'HCU_HY4_FLASH_MLS_SPECIALIZATION_LIB': '958105abd325fd4b9999e21f3a53696de781b1ff3fe70bb29c9875708e9f477a',
    'HCU_HY4_FLASH_MQA_RANK_ROOT': '1292cddbb008c0438febdf232a1e33ba858e697ec0a0f9e5e4e7c952b0aba35c',
    'ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH': 'd93289acdd7282f28fd54a18811d7642b4edc177b0e093d9b62a9109989f0570',
    'libhy4_top512_qualified.so': 'c6135fff90740b61345f95f2965aabf73d849ca40e129721c3a4631748eaad0a',
}

def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def check_mqa(root):
    try:
        status = json.loads((root / 'gpu_exit.json').read_text())
        cases = json.loads((root / 'gpu_result.json').read_text())
        flags = ('source_version_exact_provider_match', 'encoded_bits_exact',
                 'Top511_exact', 'sampled_FP32_MQA_passed')
        return (status['status'] == 'passed_operator_only' and len(cases) == 4 and
                all(all(case[k] is True for k in flags) and
                    case['changed_graph_replays'] == 2 for case in cases))
    except (OSError, KeyError, ValueError, TypeError):
        return False

def verify(site, external=None, env=None):
    errors = []
    if site is not None:
        for rel, sha in PACKAGES.items():
            p = site / rel
            if not p.is_file() or fingerprint(p) != sha:
                errors.append(rel)
    if external is not None:
        env = os.environ if env is None else env
        for key, sha in EXTERNAL.items():
            if key.endswith('.so'):
                path = external / 'hcu_vllm_das/models/hy_v4_flash' / key
            else:
                value = env.get(key)
                if not value:
                    errors.append(key)
                    continue
                path = Path(value)
                if key == 'HCU_HY4_FLASH_MQA_RANK_ROOT':
                    if not check_mqa(path):
                        errors.append('MQA qualification records')
                    path = path / 'encoded/kernel.so'
            if not path.is_file() or fingerprint(path) != sha:
                errors.append(key)
    return errors

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packed-rpc-src', type=Path,
                   help='Also check activated RPC overlay libraries and runtime environment variables.')
    args = p.parse_args()
    errors = []
    if sys.implementation.name != 'cpython' or sys.version_info[:2] != (3,12):
        errors.append('CPython 3.12')
    base = None
    for name, expected in VERSIONS.items():
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            errors.append(f'{name} missing')
            continue
        if dist.version != expected:
            errors.append(f'{name} version')
        if name == 'vllm':
            base = Path(dist.locate_file('')).resolve()
    errors += verify(base, args.packed_rpc_src)
    if errors:
        print('Missing or different from the measured runtime:')
        print('\n'.join(errors))
        return 1
    print('Matched package metadata and selected files.')
    if args.packed_rpc_src is None:
        print('External kernels are not checked. Pass --packed-rpc-src after staging.')
    else:
        print('Also matched packed RPC external libraries, MQA checks and BMM table.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
