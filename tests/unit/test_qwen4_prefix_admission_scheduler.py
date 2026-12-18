"""CPU-only contract tests of the actual plugin class AST, without GPU imports.

Full runtime scheduler replay is separate: these tests cover reference ownership,
admission guards, fallback layouts, and cancellation using minimal cache doubles.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
from collections import deque
import pytest


class FakeMambaSpec:
    mamba_cache_mode = "align"
    page_size_bytes = 8
    def max_memory_usage_bytes(self, config):
        return 40


class Pool:
    def __init__(self, free=100):
        self.free = free
    def get_num_free_blocks(self):
        return self.free
    def touch(self, blocks):
        for b in blocks:
            if not b.ref_cnt:
                self.free -= 1
            b.ref_cnt += 1
    def free_blocks(self, blocks):
        for b in blocks:
            assert b.ref_cnt > 0
            b.ref_cnt -= 1
            if not b.ref_cnt:
                self.free += 1


class Base:
    def __init__(self, manager, connector=None):
        self.kv_cache_manager = manager
        self.connector = connector
        self.running = []
        self.waiting = deque()
        self.requests = {}
        self.vllm_config = NS(num_lookahead_tokens=3)
        self.num_spec_tokens = 3
        self.max_model_len = 1048576
    def add_request(self, r):
        self.requests[r.request_id] = r
        self.waiting.append(r)
    def schedule(self, throttle_prefills=False):
        self.last_throttle_prefills = throttle_prefills
        return "native-schedule"
    def _free_request(self, r, delay_free_blocks=False):
        self.requests.pop(r.request_id, None)
        return (None, None)


@pytest.fixture
def cls():
    path = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/qwen4/prefix_admission_scheduler.py"
    tree = ast.parse(path.read_text())
    # Execute the exact production class body, substituting only its external
    # dependencies. No algorithm is copied into this test.
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    ns = {"AsyncScheduler": Base, "MambaSpec": FakeMambaSpec}
    exec(compile(tree, str(path), "exec"), ns)
    return ns["HybridPrefillAsyncScheduler"]


def block(n, refs=0, null=False):
    return NS(block_id=n, ref_cnt=refs, is_null=null, pool=None)


def request(rid="r", computed=0, length=100):
    return NS(request_id=rid, num_computed_tokens=computed,
              num_prompt_tokens=length, num_tokens=length,
              is_prefill_chunk=False, is_finished=lambda: False)


def manager(hit=None, free=100, needed=5, host=False, enabled=True):
    pool = Pool(free)
    hit = hit or []
    calls = []
    mamba = NS(kv_cache_spec=FakeMambaSpec(), req_to_blocks={})
    coordinator = NS(single_type_managers=[mamba],
                     get_num_blocks_to_allocate=lambda **kw: needed)
    def allocate(r, *args, **kwargs):
        calls.append(r.request_id)
        return object()
    return NS(block_pool=pool, enable_caching=enabled,
              kv_cache_config=NS(kv_cache_groups=[NS(host_resident=host)]),
              coordinator=coordinator,
              empty_kv_cache_blocks=NS(blocks=((),)),
              get_computed_blocks=lambda r: (NS(blocks=(tuple(hit),)), 32 if hit else 0, 0),
              allocate_slots=allocate, calls=calls)


@pytest.mark.parametrize("opts", [{"connector": object()}, {"host": True}, {"enabled": False}])
def test_unsupported_keeps_native(cls, opts):
    connector = opts.pop("connector", None)
    m = manager(**opts)
    native = m.allocate_slots
    s = cls(m, connector)
    assert not s._das_local_hybrid
    assert m.allocate_slots is native
    s.add_request(request())
    assert not s._das_prefix_retentions


def test_real_hit_retained_once_and_abort_freed(cls):
    b = block(1)
    m = manager(hit=[b, b, block(0, null=True)])
    s = cls(m)
    s.add_request(request())
    assert b.ref_cnt == 1
    assert m.block_pool.free == 99
    assert s.schedule() == "native-schedule"
    assert b.ref_cnt == 1
    s._free_request(s.requests["r"])
    assert b.ref_cnt == 0 and m.block_pool.free == 100
    assert not s._das_prefix_retentions


def test_cold_request_does_not_invent_hit(cls):
    s = cls(manager())
    s.add_request(request())
    assert not s._das_prefix_retentions


def test_partial_progress_not_re_retained(cls):
    b = block(1)
    s = cls(manager(hit=[b]))
    s.add_request(request(computed=1))
    assert b.ref_cnt == 0


def test_future_peak_counts_same_step_prefill_not_stale_flag(cls):
    s = cls(manager())
    r = request(computed=1)
    assert r.is_prefill_chunk is False
    s.running = [r]
    assert s._das_future_blocks(((),)) == 5
    r.num_computed_tokens = r.num_prompt_tokens
    assert s._das_future_blocks(((),)) == 0


def test_mamba_counts_private_physical_not_null_table_entries(cls):
    m = manager(); s = cls(m); s.running = [request(computed=1)]
    private = block(1, refs=1)
    m.coordinator.single_type_managers[0].req_to_blocks["r"] = [block(0, null=True)] * 99 + [private]
    assert s._das_future_blocks(((),)) == 4
    # A block the new candidate will share stops being exclusive scratch.
    assert s._das_future_blocks(((private,),)) == 5


def test_future_reservation_rejects_over_admission(cls):
    m = manager(free=9, needed=5); s = cls(m)
    s.running = [request("active", computed=1)]
    assert m.allocate_slots(request("new"), 64, full_sequence_must_fit=True) is None
    assert not m.calls and s._das_admission_denials == 1


def test_success_preserves_prefix_until_request_finish(cls):
    b = block(1); m = manager(hit=[b]); s = cls(m); s.add_request(request())
    def native(r, *args, **kwargs):
        m.block_pool.touch([b])
        return "allocated"
    s._das_native_allocate = native
    assert m.allocate_slots(s.requests["r"], 64, full_sequence_must_fit=True) == "allocated"
    assert b.ref_cnt == 2 and s._das_prefix_retentions
    s._free_request(s.requests["r"])
    assert b.ref_cnt == 1 and not s._das_prefix_retentions


def test_no_running_releases_unrelated_pins_to_avoid_deadlock(cls):
    m = manager(free=6, needed=6); s = cls(m)
    b = block(1)
    m.block_pool.touch([b]); s._das_prefix_retentions["other"] = [b]
    assert m.allocate_slots(request("head"), 64, full_sequence_must_fit=True) is not None
    assert b.ref_cnt == 0 and not s._das_prefix_retentions


def test_rejected_allocation_keeps_prefix_reference(cls):
    b = block(1); m = manager(hit=[b], free=5, needed=8); s = cls(m)
    s.add_request(request())
    assert m.allocate_slots(s.requests["r"], 64, full_sequence_must_fit=True) is None
    assert b.ref_cnt == 1 and "r" in s._das_prefix_retentions


@pytest.mark.parametrize("throttle", [False, True])
@pytest.mark.parametrize("keyword", [False, True])
def test_engine_throttle_argument_forwarded_unchanged(cls, throttle, keyword):
    # EngineCore.step_with_batch_queue calls schedule(bool) positionally.
    # Native callers also use the named argument. Never discard the signal.
    s = cls(manager())
    result = (s.schedule(throttle_prefills=throttle) if keyword
              else s.schedule(throttle))
    assert result == "native-schedule"
    assert s.last_throttle_prefills is throttle


def test_connector_passthrough_preserves_engine_throttle(cls):
    s = cls(manager(), connector=object())
    assert s.schedule(True) == "native-schedule"
    assert s.last_throttle_prefills is True
