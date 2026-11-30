"""Check schedule reuse for matching chunks and fresh forwards."""

import sys
from types import ModuleType, SimpleNamespace

from test_hyv4_flash_long_prefill_mqa import load_module


def test_schedule_reuse_respects_forward_key_and_lifetime(monkeypatch):
    module = load_module()
    cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda _: SimpleNamespace(
            gcnArchName="gfx936:sramecc+", multi_processor_count=80,
        ),
    )
    monkeypatch.setattr(module, "torch", SimpleNamespace(cuda=cuda))
    gemmopt = ModuleType("lightop.gemmopt")
    builds = []
    scored = []

    def make_schedule(rows, block_size, num_cu):
        builds.append((rows, block_size, num_cu))
        return object()

    def compute(query, cache, weights, rows, pages, schedule, width, **flags):
        scored.append((rows, schedule))

    gemmopt.get_paged_mqa_logits_metadata = make_schedule
    gemmopt.paged_mqa_logits = compute
    monkeypatch.setitem(sys.modules, "lightop.gemmopt", gemmopt)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        attention_config=SimpleNamespace(hisparse_config=object()),
    )
    first_layer = module.resolve_lightop_scorer(config, 16, 4)
    second_layer = module.resolve_lightop_scorer(config, 16, 4)
    rows_first, rows_second = object(), object()

    def lengths(rows):
        return SimpleNamespace(reshape=lambda _: SimpleNamespace(contiguous=lambda: rows))

    class Table:
        def __getitem__(self, index):
            return SimpleNamespace(contiguous=lambda: self)

    first, following = {}, {}
    common = (object(), object(), object())
    prefix = (123, "cuda:0", 99, 4)
    first_key = (*prefix, 0, 1024)
    next_key = (*prefix, 1024, 2048)
    another_metadata = (456, *first_key[1:])
    another_stream = (*first_key[:2], 100, *first_key[3:])
    first_layer(*common, lengths(rows_first), Table(), 4096, first, first_key)
    second_layer(*common, lengths(rows_second), Table(), 4096, first, first_key)
    second_layer(*common, lengths(rows_second), Table(), 4096, first, next_key)
    second_layer(*common, lengths(rows_second), Table(), 4096, first, another_metadata)
    second_layer(*common, lengths(rows_second), Table(), 4096, first, another_stream)
    first_layer(*common, lengths(rows_first), Table(), 4096, following, first_key)
    assert builds == [(rows_first, 64, 80)] + [(rows_second, 64, 80)] * 3 + [(rows_first, 64, 80)]
    assert scored[0][1] is scored[1][1]
    assert scored[1][0] is rows_second
    assert len({value for _, value in scored}) == 5
