"""Check immutable customer datasets and planned commands without contacting the inference service."""
from pathlib import Path
import os,json,sys,tempfile,subprocess
from transformers import AutoTokenizer
from itertools import islice
n=Path(os.environ['N'])
tok1=AutoTokenizer.from_pretrained(n/'ref_tokenizer',local_files_only=True)
tok2=AutoTokenizer.from_pretrained('/model_copy/Hy4-flash-Channel-INT4-w4a8',local_files_only=True)
kit=os.environ['KIT']
for b in ['256k','1m']:
    ds=n/'prep'/b/'datasets'
    for tag in ['*_c1.jsonl','*_c8_r2.jsonl','*_replay200.jsonl']:
        f=next(ds.glob(tag))
        with f.open() as fh:
            lines=list(islice(fh,2))
        for line in lines:
            j=json.loads(line)
            msg=[dict(role='user',content=[dict(type='text',text=j['prompt'])])]
            a,b2=[t.apply_chat_template(msg,add_generation_prompt=True,tokenize=False) for t in (tok1,tok2)]
            assert a==b2, 'unexpected template drift'
            ids=tok1.encode(a,add_special_tokens=False)
            assert ids==tok2.encode(b2,add_special_tokens=False)
            print(b,tag,'same rendered text and token IDs',len(ids),'last page tokens',(len(ids)-1)%256+1)
    with tempfile.TemporaryDirectory(dir=n/'checks') as td:
        work=Path(td)/'work'
        work.mkdir()
        for role in ['p','d']:
            path=Path(td)/role
            path.mkdir()
            chk=json.loads((n/('checked_'+role+'.json')).read_text())
            root=path if role=='p' else path/'local_d'
            args=[s.replace('@INSTANCE@',str(root)).replace('@CC@',str(path/'cc')) for s in chk]
            cc=json.loads(args[args.index('--compilation-config')+1])['cache_dir']
            (path/'cold.json').write_text(json.dumps(dict(role=role,cache=str(path/'cc'),compile=cc,env=dict(TRITON_CACHE_DIR=str(path/'cc/triton')),preexisting_files=[])))
            (path/'state.json').write_text(json.dumps(dict(role=role,phase='service_starting',argv=args,http_port=int(args[args.index('--port')+1]))))
            subprocess.run([sys.executable,'-I',str(n/os.getenv('TEST_MANIFEST','manifest.py')),b,role,'offline',str(work),str(path)],check=True)
            subprocess.run([sys.executable,'-I',kit,'validate-manifest','--profile','hy4-flash-'+b,str(work/'vendor_manifest.yaml')],check=True)
