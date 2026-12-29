# SPDX-License-Identifier: Apache-2.0
"""Compare row alignment specialization in two iHC kernels in an isolated cache."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile


def stage(source, dst, dynamic):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != '25428502aa6f85e68ca57342e49e74855ae0403908dedf7fbddbcfed342b19b6':
        raise ValueError("Use the reviewed combo34 or t34 iHC source")
    s = data.decode()
    # Extract only the two stage1 kernels. The original file stays untouched.
    fragment = s[s.index('@triton.jit\ndef _pre_stage1_gemm_mix'):s.index('def _ihc29_post_pre')]
    fragment = fragment[:fragment.rindex('@triton.jit')]
    assert fragment.count('@triton.jit') == 2
    if dynamic:
        fragment = fragment.replace('@triton.jit', '@triton.jit(do_not_specialize_on_alignment=["N"])')
    dst.write_text('import triton\nimport triton.language as tl\n' + fragment)
    compile(dst.read_text(), str(dst), 'exec')


def run(files):
    import torch
    import triton
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == 'gfx938'
    torch.manual_seed(20261229)
    mods = []
    for path in files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods.append(mod)
    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device='cuda', dtype=dtype)
    weights = rand(12288, 32)
    hashes = [{}, {}]
    for n in (1024, 1025, 2048, 2049, 4096, 4097, 10158, 10210, 10212, 10214, 10240):
        residual = rand(n, 12288)
        x = rand(n, 3072)
        gate = rand(n, 4, dtype=torch.float32)
        for post in (False, True):
            bm, bk = ((32 if n >= 4096 else 16), 128) if post else (
                (64 if n >= 2048 else 16), (64 if n >= 4096 else 128))
            for i, mod in enumerate(mods):
                def output(cols, dtype=torch.float32):
                    return torch.full((n+1, cols), 123+i, device='cuda', dtype=dtype)
                out = [output(16), output(1)]
                kwargs = dict(K_TOTAL=12288, BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
                              num_stages=2, enable_fp_fusion=False)
                if post:
                    out.insert(0, output(12288, torch.bfloat16))
                    kwargs.update(HIDDEN_SIZE=3072, HC_MULT=4)
                    kernel, args = mod._post_pre_stage1_gemm_mix, [x, residual, gate]
                else:
                    kernel, args = mod._pre_stage1_gemm_mix, [residual]
                obj = kernel[(triton.cdiv(n,bm),)](*args, weights, *out, n, **kwargs)
                hashes[i].setdefault((post,bm,bk), set()).add(obj.hash)
                for y in out:
                    assert (y[-1] == 123+i).all()
                if not i:
                    ref = out
                else:
                    for a,b in zip(ref,out):
                        assert torch.equal(a[:-1].view(torch.uint8), b[:-1].view(torch.uint8))
                del out
            del ref
        print(json.dumps(dict(rows=n, exact=True, guard=True)))
    counts = [sum(map(len, d.values())) for d in hashes]
    print(json.dumps(dict(base=counts[0], dynamic=counts[1], tiles=len(hashes[0]))))
    assert hashes[0].keys() == hashes[1].keys() and counts[1] == 5 < counts[0]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp)/f'ihc_probe_{k}.py' for k in range(2)]
        for i, path in enumerate(files):
            stage(args.src, path, i)
        if args.gpu:
            run(files)
