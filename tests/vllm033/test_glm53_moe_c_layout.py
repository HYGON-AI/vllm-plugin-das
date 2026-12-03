"""MOE_C packing identity contracts; native expert execution is separate."""
from types import SimpleNamespace
from hcu_vllm_das.moe import aiter_fp8 as api


def config(mode=10001103, tile=16, **kwargs):
    return SimpleNamespace(need_shuffle=True,need_shuffle_scale=False,
        quant_type='fp8_w8a8',solution_type='moe_c',
        config=dict(MODE=mode,BLOCK_SIZE_M=tile,**kwargs))


def test_only_moe_c_execution_choices_share_packing_identity():
    p=api.Problem(1,256,512,6144,6144,8,'bf16',architecture='gfx938')
    assert api._layout_key(p,config())==api._layout_key(p,config(11106104,96))
    assert api._layout_key(p,config())!=api._layout_key(p,config(PADDED_K=8192))
    assert api._layout_key(p,config(NEW_PACKING=1))!=api._layout_key(p,config(11106104,96,NEW_PACKING=1))
    a,b=config(),config(11106104,96)
    a.quant_type=b.quant_type='w8a8'
    assert api._layout_key(p,a)!=api._layout_key(p,b)
