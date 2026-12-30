"""Pure CPU partition invariants before any stateful GPU qualification."""
import random
import runpy
import weakref
from pathlib import Path

import pytest

_grouped = runpy.run_path(str(Path(__file__).parents[2] /
    'vllm_hcu/patch/worker/op_opt/_ck_gdn_grouped.py'))
plan_groups = _grouped['plan_groups']
grouped_prefill = _grouped['grouped_prefill']


def check(lengths, block=32768):
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    groups = plan_groups(bounds, block)
    cursor = 0
    seen = [[] for _ in lengths]
    for group in groups:
        assert 0 < sum(hi - lo for _, lo, hi in group) <= block
        assert len({sequence for sequence, _, _ in group}) == len(group)
        assert [s for s, _, _ in group] == list(range(group[0][0], group[-1][0] + 1))
        for sequence, lo, hi in group:
            assert lo == cursor and bounds[sequence] <= lo < hi <= bounds[sequence + 1]
            assert (lo - bounds[sequence]) % 64 == 0
            if hi < bounds[sequence + 1]:
                assert hi - lo == block
            seen[sequence].append((lo, hi))
            cursor = hi
    assert cursor == bounds[-1]
    for sequence, pieces in enumerate(seen):
        assert pieces[0][0] == bounds[sequence] and pieces[-1][1] == bounds[sequence + 1]
        assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))


def test_adversarial_long_tails_and_many_short_sequences():
    for lengths in ([65535], [32768, 32767], [32769, 65, 1],
                    [1] * 32, [64, 65, 67, 8192, 32769],
                    [6336, 19008, 19008, 21120], [1000] * 64, [40960, 40960, 40960, 8190], [131070]):
        for block in (32768, 49152, 65536):
            check(lengths, block)


def test_deterministic_ragged_partition_properties():
    rng = random.Random(20261213)
    for _ in range(1000):
        total = rng.randint(8192, 131070)
        count = rng.randint(1, 64)
        cuts = sorted(rng.sample(range(1, total), count - 1))
        bounds = [0] + cuts + [total]
        for block in (32768, 49152, 65536):
            check([b - a for a, b in zip(bounds, bounds[1:])], block)


@pytest.mark.parametrize("has_initial", [False, True])
def test_grouped_prefill_releases_completed_states_before_next_launch(has_initial):
    import torch

    # A full block, its one-token tail packed with a new sequence, then a
    # separate block. Only the first launch needs to carry its output state.
    bounds = [0, 65, 67, 131]
    x = torch.ones(1, bounds[-1])
    starts = torch.tensor([10., 20., 30.]) if has_initial else torch.zeros(3)
    initial = starts[:, None, None, None].expand(-1, 32, 128, 128).clone() if has_initial else None
    packed_refs = []

    def kernel(q, k, v, g, beta, workspace, *, initial_state, cu_seqlens, scale):
        assert all(ref() is None for ref in packed_refs)
        offsets = cu_seqlens.tolist() if cu_seqlens is not None else [0, len(q)]
        states = torch.empty(len(offsets) - 1, 32, 128, 128)
        out = torch.empty_like(v)
        for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
            start = initial_state[i, 0, 0, 0] if initial_state is not None else 0
            out[lo:hi] = v[lo:hi].cumsum(0) + start
            states[i].fill_(out[hi - 1])
        if cu_seqlens is not None:
            assert offsets == [0, 1, 3] and initial_state.is_contiguous()
            packed_refs.extend((weakref.ref(initial_state), weakref.ref(states)))
        return out, states

    out, final = grouped_prefill(x, x, x, x, x, initial, bounds, kernel, {}, block=64)
    assert packed_refs
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        assert torch.equal(out[lo:hi], torch.arange(1, hi - lo + 1) + starts[i])
        assert final[i, 0, 0, 0] == starts[i] + hi - lo
    if has_initial:
        assert torch.equal(initial[:, 0, 0, 0], starts)
