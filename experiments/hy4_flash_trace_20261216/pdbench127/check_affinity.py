"""Test the production route picker on one-client snapshots. No service or device required."""
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'affinity'))
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'bin'))
import local_route
from check_route import Client, get_method, request, replay

Client.get_core_engine_for_request=get_method(sys.argv[2])
assert Path(local_route.__file__).resolve().parent==Path(sys.argv[1]).resolve()/'bin'
for waiting,running,kv,inflight,sticky in (
        (0,0,0,0,True),(1,0,.1,1,True),(2,1,.45,3,True),(3,0,.1,3,False),
        (0,10,.94,10,True),(1,1,.51,2,False),(0,0,.95,0,False),
        (1,10,0,9,False),(1,0,.1,11,False),(1,0,.1,10,True)):
    client=Client()
    route=local_route.LocalRoute(client)
    first=request(7)
    owner=route(first)
    client.finish(first)
    client.lb_engines[0]=[waiting,running,kv]
    client.engine_inflight[owner]=inflight
    same=request(7)
    result=route(same)
    assert same.data_parallel_rank is None
    assert (owner==result)==sticky
    assert client.reqs_in_flight[same.request_id]==result
    client.finish(same)
    assert client.engine_inflight[owner]==inflight
    assert not client.reqs_in_flight
    other=request(7)
    other.cache_salt='different'
    assert local_route.prompt_key(other)!=local_route.prompt_key(same)
    other.data_parallel_rank=14
    assert route(other)==bytes([14]) and other.data_parallel_rank==14
    client.finish(other)
print('PASS 10 pressure, queue, salt, rank and inflight cases')
replay(False)
replay(True)
