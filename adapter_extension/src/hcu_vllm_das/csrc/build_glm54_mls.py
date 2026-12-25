"""Build a private gfx938 CT variant against deepgemm-das 03122cd."""
from pathlib import Path
import subprocess,sys,tempfile

def build(root,output):
    src=Path(root)/'csrc/megamoe/kernels/w4a8_mls'
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('mls_gemm_core','buffer_layout_w4a8_mls','mega_moe_preprocess_w4a8_mls','mega_moe_kernel_w4a8_mls'):
            file=name+'.cuh'
            s=(src/file).read_text()
            def sub(old,new,n=1):
                nonlocal s
                if s.count(old)!=n:
                    raise RuntimeError(f'Unexpected DeepGEMM source in {file}: {old}')
                s=s.replace(old,new)
            if 'preprocess' in name:
                sub('#include <ATen/cuda/CUDAContext.h>','')
                sub('fmaxf(block_max, 1.0e-4f) * inv_127','ct_scale(block_max)',2)
                sub('1.0f / row_scale','row_scale',2)
                sub(' * inv_scale);',' / inv_scale);',8)
                sub('nearbyintf(x);','nearbyintf(ct_bf(x));')
                sub('fmaxf(-127.0f, q)','fmaxf(-128.0f, q)')
            if 'mega_moe_kernel' in name:
                sub('fmaxf(amax, 1.0e-10f) * (1.0f / 127.0f)','ct_scale(amax)',3)
                sub('const float inv_s = __frcp_rn(scale);','const float inv_s = scale;',3)
                for i in (0,1):
                    sub(f'swiglu_hw_t<kFastMath>(gv[{i}], uv[{i}], clamp_val)',f'ct_swiglu(gv[{i}],uv[{i}])')
                    sub(f'__float_as_int(fv[{i}])',f'__float_as_int(ct_bf(fv[{i}]))')
            if name=='mls_gemm_core':
                a=s.index('    const f32x2_t inv2',s.index('uint32_t pack_f32x4_to_i8x4_sum('))
                b=s.index('    rsum +=',a)
                s=s[:a]+''.join(f'    const int32_t q{i} = ct_q({x},inv);\n' for i,x in enumerate('abcd'))+s[b:]
            (Path(tmp)/file).write_text(s)
        subprocess.run(['aicc','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-mcode-object-version=5','-mllvm',
            '-support-768-vgprs=true','-DHIP_ENABLE_WARP_SYNC_BUILTINS','--offload-arch=gfx938',
            '-fPIC','-shared','-I'+tmp,str(Path(__file__).with_name('glm54_mls.hip')),'-o',output],check=True)

if __name__=='__main__':
    build(*sys.argv[1:])
