# SPDX-License-Identifier: Apache-2.0
"""Single-host first-token rendezvous: do not queue unverifiable D work."""
import asyncio
import json
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from hcu_vllm_das import mooncake_parallel_seed as join


@pytest.mark.parametrize('fault', ['none', 'transfer', 'digest', 'length', 'terminal'])
def test_join_after_render(monkeypatch,fault):
    async def run(directory):
        monkeypatch.setenv('DAS_MOONCAKE_JOIN_DIR',str(directory))
        order=[]
        class Serving:
            async def render_completion_request(self,request):
                order.append('render')
                return [{'prompt_token_ids':[5,13,29]}]
        join.install(Serving)
        key=str(uuid.uuid4());transfer='xfer-'+key
        seed={'version':1,'token_id':11,'prompt_tokens':3,'terminal':False}
        args={'version':1,'pending':True}
        params={join.FIRST_TOKEN_KEY:args,'do_remote_prefill':True,'transfer_id':transfer}
        req=SimpleNamespace(kv_transfer_params=params)
        async def answer(reader,writer):
            await reader.readexactly(8)
            order.append('seed')
            receipt={'transfer_id':transfer,'digest':join.digest([5,13,29]),'seed':dict(seed)}
            if fault=='transfer':receipt['transfer_id']='different'
            if fault=='digest':receipt['digest']=join.digest([5,13,28])
            if fault=='length':receipt['seed']['prompt_tokens']=2
            if fault=='terminal':receipt['seed']['terminal']=True
            writer.write((json.dumps(receipt)+'\n').encode());await writer.drain();writer.close()
        async with await asyncio.start_unix_server(answer,str(directory/key)):
            if fault=='none':
                await Serving().render_completion_request(req)
                assert params[join.FIRST_TOKEN_KEY]==seed
            else:
                with pytest.raises(ValueError):await Serving().render_completion_request(req)
                assert params[join.FIRST_TOKEN_KEY] is args
        assert order==['render','seed']
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        asyncio.run(run(Path(tmp)))
