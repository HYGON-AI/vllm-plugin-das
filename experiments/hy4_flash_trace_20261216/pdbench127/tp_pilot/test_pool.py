import asyncio,io,json
from aiohttp import web
from aiohttp.test_utils import TestServer,TestClient
from local_pool import Pool
async def main():
    log=io.StringIO()
    upstream=[]
    bodies=[]
    def app(i):
        a=web.Application()
        async def post(req):
            b=await req.read()
            bodies.append((i,b))
            await asyncio.sleep(.01)
            return web.Response(body=b,status=429 if b==b'fail' else 200)
        async def metrics(req):
            return web.Response(text='vllm:prefix_cache_queries_total{worker="'+str(i)+'"} '+str(i+3)+'\n')
        a.router.add_post('/v1/chat/completions',post)
        a.router.add_get('/metrics',metrics)
        return a
    try:
        for i in range(8):
            s=TestServer(app(i))
            await s.start_server()
            upstream.append(s)
        pool=Pool([str(s.make_url('/')).rstrip('/') for s in upstream],log)
        async with TestClient(TestServer(pool.app())) as c:
            async def send(b):
                r=await c.post('/v1/chat/completions',data=b,headers={'Content-Type':'application/json'})
                assert await r.read()==b and r.status==(429 if b==b'fail' else 200)
            await asyncio.gather(*(send(str(i).encode()) for i in range(16)))
            assert pool.n==[2]*8 and pool.live==[0]*8
            await send(b'fail')
            assert len(bodies)==17 and sum(1 for i,b in bodies if b==b'fail')==1
            a=await (await c.get('/metrics')).text()
            assert sum(int(l.split()[-1]) for l in a.splitlines() if l.startswith('vllm:'))==52
            rows=[json.loads(l) for l in log.getvalue().splitlines()]
            assert len(rows)==17 and rows[-1]['status']==429
    finally:
        for server in upstream:await server.close()
    print('8 mock endpoints, 16 passthrough calls, 1 non-retried 429, query sum 52')
if __name__=='__main__':asyncio.run(main())
