"""Pure CPU partition invariants before any stateful GPU qualification."""
import random
import runpy
from pathlib import Path

plan_groups = runpy.run_path(str(Path(__file__).parents[2] /
    'vllm_hcu/patch/worker/op_opt/_ck_gdn_grouped.py'))['plan_groups']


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
