"""Internal loopback fan-out for independent P instances. No request rewrites, retries, or response buffering."""
import asyncio
import json
from pathlib import Path
import re
import sys
import time
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

class Pool:
    def __init__(self,urls,log):
        self.urls=urls
        self.live=[0]*len(urls)
        self.n=[0]*len(urls)
        self.log=log
        self.ids=0
    async def prepare(self,app):
        self.session=ClientSession(connector=TCPConnector(limit=0),trust_env=False,
                timeout=ClientTimeout(total=600,sock_connect=10),auto_decompress=False,
                headers={'Accept-Encoding':'identity'})
        yield
        await self.session.close()
    async def get(self,request):
        async def fetch(url):
            async with self.session.get(url+request.path,allow_redirects=False) as r:
                if r.status!=200:raise web.HTTPServiceUnavailable()
                return await r.read()
        parts=await asyncio.gather(*[fetch(url) for url in self.urls])
        if request.path=='/metrics':
            # Original pdbench sums labelled counters. Keep each worker scrape intact.
            return web.Response(body=b'\n'.join(b'# pool_instance '+str(i).encode()+b'\n'+p for i,p in enumerate(parts)),
                                content_type='text/plain')
        if request.path=='/v1/models':
            def signature(p):return {(r['id'],r.get('max_model_len')) for r in json.loads(p)['data']}
            if any(signature(p)!=signature(parts[0]) for p in parts):raise web.HTTPServiceUnavailable()
            return web.Response(body=parts[0],content_type='application/json')
        return web.Response(body=parts[0])
    async def post(self,request):
        data=await request.read()
        i=min(range(len(self.urls)),key=lambda j:(self.live[j],self.n[j],j))
        self.live[i]+=1
        self.n[i]+=1
        self.ids+=1
        row=dict(t=time.time(),id=self.ids,instance=i,active=self.live[i],input_bytes=len(data))
        try:
            async with self.session.post(self.urls[i]+request.path_qs,data=data,allow_redirects=False,
                         headers={'Content-Type':request.headers['Content-Type']}) as r:
                row['status']=r.status
                resp=web.StreamResponse(status=r.status,headers={'Content-Type':r.headers.get('Content-Type','application/octet-stream')})
                await resp.prepare(request)
                async for block in r.content.iter_any():
                    if 'first' not in row:row['first']=time.time()
                    await resp.write(block)
                await resp.write_eof()
                return resp
        except BaseException as e:
            row['error']=type(e).__name__
            raise
        finally:
            self.live[i]-=1
            row['end']=time.time()
            print(json.dumps(row),file=self.log,flush=True)
    def app(self):
        app=web.Application(client_max_size=12*1024*1024)
        app.cleanup_ctx.append(self.prepare)
        for path in ('/health','/v1/models','/metrics'):app.router.add_get(path,self.get)
        app.router.add_post('/v1/chat/completions',self.post)
        return app
def build(path):
    assert re.fullmatch('tp(2|4|8)_q[0-9]+_v[0-9]+',path.name)
    assert path.parent==Path('/model_copy/chenhw5_hy4_night_20261216') and path.resolve()==path
    t=int(path.name[2])
    urls=[]
    for offset in range(0,16,t):
        d=json.loads((path/f'gpu{offset}/start.json').read_bytes())
        assert d['env']['HIP_VISIBLE_DEVICES']==','.join(map(str,range(offset,offset+t)))
        cmd=d['argv']
        assert int(cmd[cmd.index('--tensor-parallel-size')+1])==t
        assert int(cmd[cmd.index('--port')+1])==31000+offset
        urls.append('http://127.0.0.1:'+str(31000+offset))
    return urls
if __name__=='__main__':
    path=Path(sys.argv[1])
    with (path/'requests.jsonl').open('x') as stream:
        web.run_app(Pool(build(path),stream).app(),host='127.0.0.1',port=31300,access_log=None)
