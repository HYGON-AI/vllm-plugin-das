"""Create an isolated TP2 adapter from the pinned generic Flash variant and measured AITER modes."""
import sys, json, csv, shutil, hashlib
from pathlib import Path
from tp_trial import BASE,here,filehash
import run_candidate

def build(name,probes):
    assert name.isalnum() and not sys.flags.optimize
    target=here/name
    assert not target.exists() and here==BASE/'tpcheck18'
    src=run_candidate.inventory(fix=True)
    assert src==BASE/'variants/attn_f610f2e2/adapter_extension/src'
    choices={}
    for probe in probes:
        assert probe.isalnum()
        path=here/probe
        data=json.loads((path/'choice.json').read_bytes())
        passed=json.loads((path/'passed.json').read_bytes())
        table='tuned_moe_c_w4a8_channel.csv'
        assert data['sha256']==passed['sha256']==filehash(path/table) and passed['nrmse_max']<=.03
        assert data['shape']==[512,768,1536,16] and data['arch']=='gfx938' and data['cu']==64
        stats=json.loads((path/'micro.json').read_bytes())
        assert [row['m'] for row in stats]==[1,16,256,2048,4176,8192]
        with (path/table).open() as f:
            row,=csv.DictReader(f)
        assert row['sol_id']==data['pair']
        for r in stats:
            assert r['finite'] and r['nrmse']<=.03 and r['us']>0
            k=r['m']
            if k not in choices or choices[k][0]>r['us']:
                choices[k]=(r['us'],dict(row,token=k,time_us=r['us']),r['nrmse'])
    target.mkdir(mode=0o700)
    with (target/table).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        w.writeheader()
        for _,item,_ in choices.values():w.writerow(item)
    data.update(sha256=filehash(target/table),pair={str(k):x[1]['sol_id'] for k,x in choices.items()},probes=probes)
    (target/'choice.json').write_text(json.dumps(data,indent=2))
    (target/'passed.json').write_text(json.dumps(dict(sha256=data['sha256'],nrmse_max=max(x[2] for x in choices.values()))))
    shutil.copytree(src,target/'src')
    mod=target/'src/hcu_vllm_das/models/hy_v4_flash'
    shutil.copy2(here/'tp_moe.py',mod/'tp_moe.py')
    f=mod/'aiter_w4a8_moe.py'
    line='def _vendor_api():'
    before=f.read_text()
    assert before.count(line)==1
    f.write_text(before.replace(line,'''from functools import lru_cache
@lru_cache(maxsize=1)
def _tp2_local_table():
    from .tp_moe import install
    from pathlib import Path
    info=install(Path(__file__).resolve().parents[4])
    print("TP2 AITER W4A8 table",info["sha256"],flush=True)
    return info

def _vendor_api():
    _tp2_local_table()'''))
    hook="        self._weights_processed = True"
    payload=hook+'''
        if not raw_offload and self._vendor_config.solution_type == self._api.moe_c:
            print("HY4 W4A8 MoE: backend=aiter_moe/moe_c", experts, self.intermediate, self.hidden,
                  self.moe.experts_per_token, prepared.layout, flush=True)'''
    data=f.read_text()
    assert data.count(hook)==1
    f.write_text(data.replace(hook,payload))
    assert f.resolve().parents[4]==target
    print((target/'choice.json').read_text())
if __name__=='__main__':build(sys.argv[1],sys.argv[2:])
