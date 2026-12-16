"""Offline identity check at the vLLM chat boundary without an engine or network."""
from pathlib import Path
import json
import time
from types import SimpleNamespace
import torch
torch.cuda._lazy_init=lambda *a,**k: (_ for _ in ()).throw(AssertionError("No device initialization"))
from vllm.renderers.hf import safe_apply_chat_template
from vllm.tokenizers.hf import maybe_make_thread_pool,get_cached_tokenizer
from transformers import AutoTokenizer
from parallel_chat import make_parallel_apply

tok=AutoTokenizer.from_pretrained('ref_tokenizer',local_files_only=True)
tok=get_cached_tokenizer(tok)
maybe_make_thread_pool(tok,2)
template=tok.chat_template
args=dict(chat_template=template, tokenize=True,return_dict=False,
          add_generation_prompt=True,continue_final_message=False,tools=None,
          documents=None)
cases=[]
for bucket in ['1m','256k']:
    f,=(Path('prep')/bucket/'datasets').glob('*_c2_r2.jsonl')
    with f.open() as data:
        text=json.loads(next(data))['prompt']
    cases.append([dict(role='user',content=[dict(type='text',text=text)])])
def run():
    for c in cases:
        t=time.monotonic()
        ids=safe_apply_chat_template(SimpleNamespace(),tok,c,**args)
        yield ids,round((time.monotonic()-t)*1000,2)
reference=list(run())
apply,pool=make_parallel_apply(tok)
tok.apply_chat_template=apply
for i in range(2):
    for (actual,t),(expected,base_t) in zip(run(),reference):
        if expected!=actual: raise AssertionError('ID mismatch')
        print(json.dumps(dict(round=i+1,tokens=len(actual),match=True,base_ms=base_t,trial_ms=t)))
pool.shutdown()
assert not torch.cuda.is_initialized()
