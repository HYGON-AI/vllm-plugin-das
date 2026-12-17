"""Offline check of the complete async text-only vLLM renderer argument path."""
import asyncio
from pathlib import Path
import json
import time
from types import SimpleNamespace as NS
import torch
torch.cuda._lazy_init=lambda *a,**k: (_ for _ in ()).throw(AssertionError("No device initialization"))
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tokenizers.hf import get_cached_tokenizer
from transformers import AutoTokenizer
import parallel_prompt as pc
token='ref_tokenizer'
model=NS(enable_prompt_embeds=False, hf_config=NS(model_type='hy_v4_flash'),
         renderer_num_workers=1, supports_multimodal_inputs=False, max_model_len=327680, is_encoder_decoder=False,
         multimodal_config=None, revision=None, code_revision=None,
         tokenizer_revision=None, tokenizer=token, model=token,
         trust_remote_code=True,allowed_local_media_path='',allowed_media_domains=None)
config=NS(model_config=model,parallel_config=NS(_api_process_rank=0))
tok=get_cached_tokenizer(AutoTokenizer.from_pretrained(token,local_files_only=True))
print('tok',type(tok),tok.is_fast)
base=HfRenderer(config,tok)
pc.install()
renderer=HfRenderer(config,tok)
async def render(r, text, output, **opts):
    request=ChatCompletionRequest(model="hy4-flash-int4-w4a8", messages=[dict(role="user",content=text)],
                                  temperature=0.9,stream=True,max_completion_tokens=output,**opts)
    online=NS(renderer=r,model_config=model,trust_request_mm_kwargs=False,reasoning_effort_map=None)
    conversation,(engine,)=await OnlineRenderer.preprocess_chat(
        online,request,request.messages,None,'auto',None)
    engine.pop("arrival_time",None)
    return engine


async def main():
    for b,output in [('1m',524),('256k',848)]:
        files=Path('prep')/b/'datasets'
        for suffix,count in [('_c1.jsonl',2),('_c7_r2.jsonl',1),('replay*.jsonl',1)]:
            import itertools
            matches=list(files.glob('*'+suffix))
            if not matches and 'replay' in suffix:
                matches=list(files.glob('*_donly*.jsonl'))
            assert len(matches)==1,matches
            with matches[0].open() as f:
                for row in itertools.islice(f,count):
                    text=json.loads(row)['prompt']
                    timing=[]
                    for r in (base,renderer,renderer):
                        t=time.monotonic()
                        value=await render(r,text,output if 'replay' in suffix else 1)
                        timing.append(round((time.monotonic()-t)*1000))
                        if r is base:
                            ref=value
                        assert ref==value
                    assert renderer._hy4_checked.is_set()
                    print(b,suffix,len(value['prompt_token_ids']),timing)
    for opts in ({'return_token_offsets':True},{'add_special_tokens':True},
                 {'truncate_prompt_tokens':512},{'cache_salt':'test-1'}):
        text=('你好42   1  22 abc!'*10000)
        assert await render(base,text,10,**opts)==await render(renderer,text,10,**opts)
    assert not torch.cuda.is_initialized()
    print('PASS async preprocessing and fallback')
asyncio.run(main())
