"""Internal tokenizer-only check using six customer-generated prompt strings."""
import os, sys
from pathlib import Path
import urllib.request, json
from itertools import takewhile
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent/'dataset'))
from gen_prefix_dataset import TokenPadder, build_prefix, build_suffix
import importlib.util
spec=importlib.util.spec_from_file_location('pdbench', sys.argv[1])
kit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)
tok=AutoTokenizer.from_pretrained(sys.argv[2],local_files_only=True,trust_remote_code=False)
pad=TokenPadder(tok,compensate_special=True)
op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for bucket in ['hy4-flash-256k','hy4-flash-1m']:
    kit.select_profile(bucket)
    cfg=kit.PROTO
    prefix, _=build_prefix(pad,cfg['prefix_tokens'])
    prior=None
    for i in (1,2,40):
        suffix,_=build_suffix(pad,cfg['suffix_tokens'],5000000+i)
        messages=[dict(role='user',content=[dict(type='text',text=prefix+suffix)])]
        body=json.dumps(dict(model='hy4-flash-int4-w4a8',messages=messages,add_generation_prompt=True)).encode()
        req=urllib.request.Request('http://127.0.0.1:29420/tokenize',data=body,headers={'Content-Type':'application/json'})
        with op.open(req,timeout=30) as resp: x=json.load(resp)
        tokens=x['tokens']
        assert len(tokens)==x['count']
        n=len(tokens)
        out=dict(bucket=bucket,index=i,nominal=cfg['input_mean'],server_template=n,
                 block=256,residual_if_last_token_replayed=(n-1)%256+1)
        if prior:
            out['shared_with_first']=sum(1 for _ in takewhile(lambda pair:pair[0]==pair[1],zip(prior,tokens)))
        else:prior=tokens
        print(json.dumps(out),flush=True)
