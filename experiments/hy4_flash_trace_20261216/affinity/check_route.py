# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed 0.33 routing method offline on synthetic engine states."""
import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from local_route import LocalRoute, prompt_key


def get_method(path):
    source = Path(path).read_bytes()
    if sha256(source).hexdigest() != 'a94b13d205356e052d4447a1ba8dccd87f5925da0aad9d288c05ee4145eb418a':
        raise ValueError('Unreviewed Core revision')
    cls = next(n for n in ast.parse(source).body
               if isinstance(n, ast.ClassDef) and n.name == 'DPLBAsyncMPClient')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'get_core_engine_for_request')
    scope = dict(sys=sys, EngineCoreRequest=object, EngineIdentity=bytes,
                 get_late_interaction_engine_index=lambda *args: None)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
    return scope[method.name]


class Client:
    client_count = 1
    eng_start_index = 0

    def __init__(self):
        self.core_engines = [bytes([k]) for k in range(16)]
        self.reqs_in_flight = {}
        self.streaming_reqs = set()
        self.engine_inflight = Counter()
        self.lb_engines = [[0, 0, 0.0] for _ in range(16)]

    def finish(self, req):
        engine = self.reqs_in_flight.pop(req.request_id)
        self.engine_inflight[engine] -= 1
        # Model a fresh idle coordinator snapshot at each request boundary.
        self.lb_engines = [[0, 0, 0.0] for _ in range(16)]


def request(index):
    return SimpleNamespace(request_id=str(index), prompt_token_ids=[2]*1023+[index],
                           cache_salt=None, mm_features=None, prompt_embeds=None,
                           data_parallel_rank=None, lora_request=None,
                           pooling_params=None, resumable=False)


def check():
    client = Client()
    route = LocalRoute(client, limit=2)
    r = request(0)
    first = route(r)
    assert route(r) == first and client.engine_inflight[first] == 1
    client.finish(r)
    assert route(r) == first and r.data_parallel_rank is None
    client.finish(r)
    r.data_parallel_rank = 7
    assert route(r) == bytes([7]) and r.data_parallel_rank == 7
    client.finish(r)
    r.data_parallel_rank = None
    r.cache_salt = 'alternate'
    assert route(r) != first
    client.finish(r)
    r.cache_salt = None
    client.lb_engines[0][0] = 2
    assert route(r) != first
    client.finish(r)
    route(request(1))
    route(request(2))
    assert len(route.routes) == 2 and prompt_key(r) not in route.routes
    for name in ('lora_request', 'pooling_params', 'mm_features', 'resumable', 'prompt_embeds'):
        q = request(8)
        setattr(q, name, True)
        assert prompt_key(q) is None
    c = Client()
    choose = LocalRoute(c)
    q = request(9)
    assert choose(q) == bytes([0])
    c.finish(q)
    c.engine_inflight[bytes([0])] = 11
    assert choose(q) != bytes([0])
    c.finish(q)
    c.core_engines.reverse()
    choose(q)
    assert not choose.routes
    print('PASS: native accounting, explicit rank, salt, overload, eviction, bypass, topology')


def replay(local):
    c = Client()
    choose = LocalRoute(c) if local else c.get_core_engine_for_request
    def submit(i):
        r = request(i)
        picked = choose(r)
        c.finish(r)
        return picked
    owners = [submit(i) for i in range(200)]
    matches = sum(submit(i) == owners[i] for i in range(200))
    assert set(Counter(owners).values()) == {12, 13}
    print('Serial replay same rank', 'candidate' if local else 'original', matches, '/ 200')
    if local:
        assert matches == 200


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    Client.get_core_engine_for_request = get_method(sys.argv[1])
    check()
    replay(False)
    replay(True)
