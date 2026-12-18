import ast
from importlib import util
from pathlib import Path
from types import SimpleNamespace

import pytest


_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/compact_prefill.py"
)
_SPEC = util.spec_from_file_location("hyv4_flash_compact_prefill", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
_LEAF = util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_LEAF)


@pytest.mark.parametrize(
    ("seq_lens", "query_tokens", "expected"),
    [
        ([462, 901, 2738], 4096, [0, 462, 1363, 4101]),
        ([1024, 1024], 1024, [0, 1024, 2048]),
        ([8192, 8192], 16384, [0, 8192, 16384]),
        ([4096], 256, None),
        ([4097, 4096], 4096, None),
        ([8192, 8193], 16384, None),
        ([], 4096, None),
        ([0, 4096], 4096, None),
    ],
)
def test_compact_prefill_keeps_context_rows_within_workspace(
    seq_lens, query_tokens, expected
):
    assert _LEAF.compact_prefill_offsets(seq_lens, query_tokens) == expected


def test_sparse_and_window_backends_use_the_compact_prefill_builder():
    source = _SOURCE.with_name("swa.py")
    classes = {"FlashSparseMetadataBuilder", "FlashSWAMetadataBuilder",
               "FlashSparseBackend", "FlashSWABackend"}
    definitions = [node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name in classes]
    compact_builder = type("CompactPrefillMetadataBuilder", (), {})
    namespace = {
        "CompactPrefillMetadataBuilder": compact_builder,
        "FlashSparseKernelBackend": object,
        "AttentionCGSupport": SimpleNamespace(UNIFORM_BATCH=object()),
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    sparse_builder = namespace["FlashSparseBackend"].get_builder_cls()
    window_builder = namespace["FlashSWABackend"].get_builder_cls()
    assert issubclass(sparse_builder, compact_builder)
    assert issubclass(window_builder, sparse_builder)
    assert not sparse_builder._window_owned_kv
    assert window_builder._window_owned_kv


def test_compact_prefill_respects_the_explicit_batch_and_absolute_row_limit():
    lengths = [4096] * 6
    assert _LEAF.compact_prefill_offsets(lengths, 24576) is None
    assert _LEAF.compact_prefill_offsets(
        lengths, 24576, max_batched_tokens=24576
    ) == list(range(0, 24577, 4096))
    assert _LEAF.compact_prefill_offsets([24577], 24576, max_batched_tokens=32768) is None


def test_hisparse_window_admission_precedes_mixed_batch_override(monkeypatch):
    import sys

    class Core:
        def __init__(self, spec, layers, config, device):
            self.use_hisparse = True
            self.fp8_use_mixed_batch = False
            self.vllm_config = config

        def build(self, *args):
            return SimpleNamespace(block_size=64, num_prefills=1, num_decodes=1,
                                   num_decode_tokens=6, num_actual_tokens=8198,
                                   compact_prefill=None)

    source = _SOURCE.with_name('sparse_backend.py')
    node = next(n for n in ast.parse(source.read_text()).body
                if getattr(n, 'name', '') == 'CompactPrefillMetadataBuilder')
    props = SimpleNamespace(gcnArchName='gfx936', multi_processor_count=80)
    cuda = SimpleNamespace(get_device_properties=lambda _: props)
    namespace = dict(FlashMLASparseMetadataBuilder=Core, _SparseMetadata=object,
                     torch=SimpleNamespace(cuda=cuda), is_hcu_platform=lambda: True,
                     fp8_fusions_enabled=lambda: True, _get_compact_prefill_gather=object,
                     compact_prefill_offsets=_LEAF.compact_prefill_offsets)
    spec = util.spec_from_file_location('window_fixture.fullgraph_runner',
                                        source.with_name('fullgraph_runner.py'))
    runner = util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setitem(sys.modules, spec.name, runner)
    namespace['__package__'] = 'window_fixture'
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    builder = namespace[node.name]
    window = type('Window', (builder,), {'_window_owned_kv': True})
    parallel = SimpleNamespace(tensor_parallel_size=4, prefill_context_parallel_size=1,
                               decode_context_parallel_size=1)
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype='fp8_ds_mla'),
                             scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
                             parallel_config=parallel)
    assert not builder(None, [], config, 0)._use_compact_prefill
    obj = window(None, [], config, 0)
    assert obj._use_compact_prefill
    obj.fp8_use_mixed_batch = True

    # One additional prefix token: don't gather an evicted SWA page.
    class Lengths:
        def __getitem__(self, key):
            assert key == slice(1, 2)
            return SimpleNamespace(tolist=lambda: [8193])

    assert obj.build(0, SimpleNamespace(seq_lens_cpu_upper_bound=Lengths())).compact_prefill is None
    parallel.tensor_parallel_size = 8
    assert not window(None, [], config, 0)._use_compact_prefill
