"""Local gfx938 W4A8 candidates, evaluated on the actual shape before serving."""
from pathlib import Path
import os, json, csv, hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def install(root, qualified=True):
    import torch
    import aiter.fused_moe_c as mod
    root=Path(root)
    cfg=root/'tuned_moe_c_w4a8_channel.csv'
    info=json.loads((root/'choice.json').read_text())
    assert info['arch']=='gfx938' and info['cu']==64 and info['shape']==[512,768,1536,16]
    assert digest(cfg)==info['sha256'] and digest(mod.__file__)==info['aiter']
    if qualified:
        report=json.loads((root/'passed.json').read_text())
        assert report['sha256']==info['sha256'] and report['nrmse_max']<=0.03
    old=mod._find_closest_channelwise_config
    def select(E,N,dtype,is_bottom,K,top_k,num_cu,arch,config_root=None,indtype=None):
        if ((E,N,dtype,K,top_k,num_cu,arch)==(512,768,'int8_w4a8',1536,16,64,'gfx938')
            and str(indtype)=='torch.bfloat16' and config_root is None):
            config_root=str(root)
        return old(E,N,dtype,is_bottom,K,top_k,num_cu,arch,config_root,indtype)
    mod._find_closest_channelwise_config=select
    return info

def generate(root,pair):
    import aiter.fused_moe_c as mod
    root=Path(root)
    root.mkdir(exist_ok=False)
    name='tuned_moe_c_w4a8_channel.csv'
    src=Path(mod._moe_c_config_root())/name
    with src.open() as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        choices={r['sol_id'] for r in reader if r['arch']=='gfx938' and r['indtype']=='torch.bfloat16'
                 and r['inter_dim']=='768' and r['model_dim'] in ('1024','2048')}
    assert pair in choices
    mod.decode_pair(pair)
    dest=root/name
    with dest.open('x') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerow(dict(arch='gfx938',quant_type='int8_w4a8_channel',indtype='torch.bfloat16',
                  token=1,inter_dim=768,model_dim=1536,expert=512,topk=16,q_size_n=0,q_size_k=0,
                  sol_type='moe_c',sol_id=pair,time_us='',cu_num=64))
    info=dict(arch='gfx938',cu=64,shape=[512,768,1536,16],pair=pair,
              sha256=digest(dest),aiter=digest(mod.__file__),original_table=digest(src))
    (root/'choice.json').write_text(json.dumps(info))
    return info
