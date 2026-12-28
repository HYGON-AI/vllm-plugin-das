#!/usr/bin/env python3
"""Rebuild the HY4 Flash EP4 W4A8 MLS experiment from an authorized checkout.

Default behavior is a source-only check. No files are installed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

REV = '00880bd30d2a78ea94ca0ce9c8b799e917475eb0'
MEGA = 'csrc/megamoe/'
KERNEL = 'mega_moe_kernel_w4a8_mls.cuh'
NATIVE = 'mega_moe_w4a8_mls.cu'
INPUT = {
    'buffer_layout_w4a8_mls.cuh': '0203e4eacd603c388f6e137c153fddfddb9fc4bbd5d9b223a67a7657a5cb5491',
    'mega_moe_decode_w4a8_mls.cuh': '9f9de73f6a7f3e4375d00ae2eb0adbeee21a6178cd657ba8edc9b9086050655a',
    KERNEL: '049ff4a1cbffd6351417c309acd131fcd3b187e6531859b181796232b83bfa8d',
    'mega_moe_preprocess_w4a8_mls.cuh': '7384585dc03e6f413f69e6d4eae741b2e8994c4402d8763c37ce7a76a52ede86',
    'mls_gemm_core.cuh': 'f4e95fdb8fdca308563ff8e7002d3ad13c623b628c151de58cf830c3652116d2',
    'repack_w4a8_mls_ob.cuh': '19118b975744eae7928d890519d3d006b2cdc363243be89abd17177a1adbd6cc',
    NATIVE: '7268b416892f01de88d99faa17fd86ef4d75507983baad5dc6842bba30043d60',
}
GENERATED = {
    KERNEL: '338f6cc227facdf88d4e159836d08bd582c129cfb9819a91d4da8a32d2b6286e',
    'experiment.hip': '0026422d79c8be46b8fe8d26e4f3e710d8de8b7e4c92189acc8536904744eb62',
}
# The default HIP compilation-unit ID varies with the absolute build paths.
# Pin the original driver ID for this exact source and retain the full .so check.
FLAGS = [
    '-cuid=4fe01f236bed35b0',
    '-O3', '-std=c++17', '-shared', '-fPIC', '-ffast-math',
    '-mllvm=-support-768-vgprs=true', '-DHIP_ENABLE_WARP_SYNC_BUILTINS',
    '-mcode-object-version=6', '--offload-arch=gfx938',
    '-Rpass-analysis=kernel-resource-usage',
]
REFERENCE_LIB = '958105abd325fd4b9999e21f3a53696de781b1ff3fe70bb29c9875708e9f477a'

# HY4-specific additions. The existing 4/5-iteration cases are untouched.
WAIT3 = r"""            static_assert(kIters == 3 || kIters == 4 || kIters == 5,
                          "fast quant path supports IH 1536/2048/2304");
            if constexpr (kIters == 3) {
                asm volatile("s_waitcnt vmcnt(0)\n"
                             : "+v"(buf[0]), "+v"(buf[1]), "+v"(buf[2]) :: "memory");
            } else if constexpr (kIters == 4) {
"""
PULL = """    // H=1536 is not divisible by 1024; use the generic stripe path with
    // runtime_h=kH so partial 512B bounds are handled exactly.
    if constexpr (kH > 0 && (kH % 1024 == 0)) {
"""

# C ABI shim. Parameter assignments come from the external native launcher.
PREFIX = r'''
#include <hip/hip_runtime.h>
#include "mega_moe_kernel_w4a8_mls.cuh"
using namespace deep_gemm::mega::w4a8_mls;
extern "C" int hy4_mls_private_launch(
    void* out_y, const int8_t* w13, const int8_t* w2,
    const float* w13sf, const float* w2sf, void* local,
    int T, int t_max, int rank, int grid, int p_arg, int p_hot,
    float activation_clamp, void* stream_ptr, int specialize) {
    if (!out_y || !w13 || !w2 || !w13sf || !w2sf || !local ||
        T<1024 || T>t_max || t_max>131072 || rank<0 || rank>=4 ||
        grid<1 || grid>256 || p_arg<1 || p_hot<p_arg ||
        !(activation_clamp>=0) || (specialize!=0 && specialize!=1)) return -1;
    const int num_ranks=4, epr=128, num_topk=16, hidden=1536, ih=1536;
    const auto u_off=UncachedIpcOffsets::compute(num_ranks,epr,t_max,num_topk,hidden);
    const auto c_off=CombineIpcOffsets::compute(t_max,num_topk,hidden);
'''
SUFFIX = r'''
    hipStream_t stream=reinterpret_cast<hipStream_t>(stream_ptr);
    if (specialize)
        w4a8_mls_fused_kernel<1536,1536,16,1,false,true><<<grid,256,0,stream>>>(P);
    else
        w4a8_mls_fused_kernel<0,0,0,1,false,true><<<grid,256,0,stream>>>(P);
    return static_cast<int>(hipGetLastError());
}
extern "C" size_t hy4_mls_params_size() {return sizeof(MlsFusedParams);}
'''
REPLACEMENTS = {
    'y.data_ptr()': 'out_y',
    'w13_ob.data_ptr<int8_t>()': 'w13',
    'w13s_tmaj.data_ptr<float>()': 'w13sf',
    'w2_ob.data_ptr<int8_t>()': 'w2',
    'w2s_ob.data_ptr<float>()': 'w2sf',
    'local_buf.data_ptr()': 'local',
}


def check(name, data, expected):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected[name]:
        raise SystemExit(f'{name} SHA256 mismatch ({digest}), aborting')


def load(root):
    files = {}
    for name in INPUT:
        path = MEGA + ('' if name == NATIVE else 'kernels/w4a8_mls/') + name
        if (root / '.git').exists():
            files[name] = subprocess.check_output(
                ['git', '-C', str(root), 'cat-file', 'blob', REV + ':' + path],
                env=dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1',
                         GIT_ALLOW_PROTOCOL='', GIT_TERMINAL_PROMPT='0'),
            )
        else:
            files[name] = (root / path).read_bytes()
        check(name, files[name], INPUT)
    return files


def specialize(files):
    # Zero-based positions in the locked source. Check hashes both before and after.
    lines = files[KERNEL].decode().splitlines(keepends=True)
    lines[102] = lines[102].replace('IH=2048/2304', 'IH=1536/2048/2304')
    lines[126] = lines[126].split('//')[0] + '// 3 (1536), 4 (2048), 5 (2304)\n'
    lines[144] = WAIT3
    lines[704] = PULL
    old = lines[980].strip().removesuffix(',')
    lines[980] = '        (' + old + ' || (kH == 1536 && kIH == 1536 && kTopk == 16)),\n'
    files[KERNEL] = ''.join(lines).encode()

    native = files.pop(NATIVE).decode()
    start = native.index('    MlsFusedParams P{};')
    assignments = native[start:native.index('    if (use_decode)', start)]
    for old, new in REPLACEMENTS.items():
        if assignments.count(old) != 1:
            raise SystemExit('Unexpected launcher ABI')
        assignments = assignments.replace(old, new)
    files['experiment.hip'] = (PREFIX + assignments + SUFFIX).encode()
    for name in GENERATED:
        check(name, files[name], GENERATED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deepgemm', required=True, type=Path,
                        help='Local checkout or unmodified source archive root')
    parser.add_argument('--out', type=Path,
                        help='Build in a new output directory. Omit to check only.')
    parser.add_argument('--compiler', default='aicc', help='DTK aicc executable')
    args = parser.parse_args()
    root = args.deepgemm.resolve(strict=True)
    files = load(root)
    specialize(files)
    report = dict(commit=REV, source_sha256=INPUT, generated_sha256=GENERATED,
                  built=False, model_qualified=False)
    if not args.out:
        print(json.dumps(report, indent=2))
        return
    out = args.out.resolve()
    compiler = shutil.which(args.compiler)
    if not compiler:
        parser.error('DTK aicc is required for --out')
    if out.is_relative_to(root):
        parser.error('--out must be outside the DeepGEMM checkout')
    out.mkdir(parents=True, exist_ok=False)
    binary = out / 'libhy4_mls_template.so'
    with tempfile.TemporaryDirectory(dir=out) as td:
        temp = Path(td)
        for name, data in files.items():
            (temp / name).write_bytes(data)
        command = [compiler, *FLAGS, '-I' + td, str(temp / 'experiment.hip'),
                   '-o', str(binary)]
        with (out / 'compile.log').open('xb') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, HIP_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'))
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    report.update(flags=FLAGS, built=True, binary_sha256=digest,
                  matches_reference_binary=(digest == REFERENCE_LIB))
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if digest != REFERENCE_LIB:
        raise SystemExit('Binary differs from reference. Do not bypass adapter validation.')


if __name__ == '__main__':
    main()
