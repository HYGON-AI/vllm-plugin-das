# SPDX-License-Identifier: Apache-2.0
"""Run the measured overlays' actual Python launchers on CPU with fake storage."""
import ast
import itertools
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


ROOT=Path(__file__).resolve().parent/'overlays'
MODEL=Path('hcu_vllm_das/models/hy_v4_flash')


def function(overlay,file,name,fakes):
    source=(ROOT/overlay/MODEL/file).read_text()
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module([fn],[]),file,'exec'),fakes)
    return fakes[name]


class Capture:
    def __init__(self,name,calls):
        self.name=name
        self.calls=calls

    def __getitem__(self,grid):
        def run(*args,**kw):
            self.calls.append((self.name,grid,args,kw))
        return run


def fake_torch():
    return NS(cuda=NS(get_device_properties=lambda d:d),empty=lambda *a,**kw:object(),
              empty_like=lambda t:object(),bfloat16='bf16',float8_e4m3fn='f8',
              float32='f32',Tensor=object)


class LaunchTests(unittest.TestCase):
    def test_fwht(self):
        calls=[]
        env=dict(torch=fake_torch(),_fwht_quantize=Capture('fwht',calls))
        fn=function('fwht29','indexpool_triton.py','fwht_quantize_triton',env)
        ns=(0,1,9999,10000,10178,162752,*range(163359,163843))
        extra_rows=set(range(163376,163841,16))
        hits=set()
        for n,on,extra,arch,stride,kind in itertools.product(
                ns,(False,True),(False,True),('gfx938:xnack-','gfx936'),(128,136),('bf16','f32')):
            env.update(_HY4_GFX938_FWHT=on,_HY4_FWHT_EXTRA29=extra)
            x=NS(device=NS(gcnArchName=arch),shape=(n,128),ndim=2,dtype=kind,
                 stride=(stride,1).__getitem__,is_contiguous=lambda:stride==128)
            calls.clear()
            result=fn(x)
            if not n:
                self.assertEqual(calls,[])
                continue
            eligible=on and arch.startswith('gfx938:') and stride==128
            changed=eligible and extra and n in extra_rows and kind=='bf16'
            if changed:hits.add(n)
            tuned=eligible and 10000<=n<=163360 or changed
            self.assertEqual(calls,[('fwht',(n,),(x,*result,stride,1),
                                     dict(num_warps=1 if tuned else 4,enable_fp_fusion=False))])
        self.assertEqual(hits,extra_rows)

    def test_post_pre(self):
        calls=[]
        env=dict(torch=fake_torch(),triton=NS(cdiv=lambda n,b:(n+b-1)//b),
                 MIX_COLS=16,HIDDEN_SIZE=3072,K_TOTAL=12288,HC_MULT=4,MIN_FUSED_ROWS=1024,
                 _supported_post_pre=lambda *a:True,
                 _ihc29_post_pre=Capture('new',calls),
                 _post_pre_stage1_gemm_mix=Capture('ref',calls),
                 _fused_pre_norm_stage2=Capture('norm',calls))
        fn=function('ihc29','ihc_pre_norm_gfx938.py','post_pre_norm',env)
        for n,on,arch,cu in itertools.product(
                (1024,4095,4096,*range(10208,10243)),(False,True),('gfx938:sramecc+','gfx936'),(64,72)):
            env['_HY4_IHC_STAGE29']=on
            x=NS(device=NS(gcnArchName=arch,multi_processor_count=cu),dtype='bf16',shape=(n,3072))
            residual,post,w,scale,base,norm,packed=[object() for _ in range(7)]
            calls.clear()
            out,hidden,new_gate=fn(x,residual,post,w,scale,base,norm,packed,2.,1.e-6,1.e-5,1.e-5)
            fresh=on and arch.startswith('gfx938:') and cu==64 and n in {10218,10220,10222}
            self.assertEqual(len(calls),2)
            name,grid,args,options=calls[0]
            self.assertEqual(name,'new' if fresh else 'ref')
            bm=32 if n>=4096 else 16
            self.assertEqual(grid,((n+bm-1)//bm,))
            self.assertEqual(args[:5],(x,residual,post,packed,out))
            self.assertEqual(args[-1],n)
            fields=dict(BLOCK_M=bm,num_warps=4,num_stages=2,enable_fp_fusion=False)
            if fresh:fields.update(BLOCK_N=16)
            else:fields.update(HIDDEN_SIZE=3072,K_TOTAL=12288,HC_MULT=4,BLOCK_K=128)
            self.assertEqual(options,fields)
            self.assertEqual(calls[1][:3],('norm',(n,),(out,*args[5:7],scale,base,norm,hidden,new_gate)))
            self.assertFalse(calls[1][3]['enable_fp_fusion'])


if __name__=='__main__':
    unittest.main()
