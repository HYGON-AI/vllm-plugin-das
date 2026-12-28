"""Verify that deferred DFly writes preserve the native transfer protocol."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def connector():
    path = (Path(__file__).parents[2] / "adapter_extension/src/hcu_vllm_das"
            / "models/hy_v4_flash/hisparse_planner_compat.py")
    tree = ast.parse(path.read_text())
    factory = next(node for node in tree.body if getattr(node, "name", "") == "_make_types")

    class NativeConnector:
        def build_connector_meta(self, scheduler_output):
            assert scheduler_output is self.output
            return self.metadata

    namespace = {}
    exec(compile(ast.Module(body=[factory], type_ignores=[]), str(path), "exec"), namespace)
    cls, _ = namespace["_make_types"](
        SimpleNamespace(DefaultKVCacheConfigBuilder=object), None,
        SimpleNamespace(HiSparseConnector=NativeConnector),
    )
    instance = cls.__new__(cls)
    instance._defer_hy4_draft_rows = True
    instance.connector_scheduler = SimpleNamespace(requests={
        "a": SimpleNamespace(num_prompt_tokens=64),
        "b": SimpleNamespace(num_prompt_tokens=128),
    })
    instance.metadata = SimpleNamespace(
        all_context_pages_resident=True,
        host_block_copies=(),
        row_mirrors={"a": (object(),), "b": (object(),)},
        command=SimpleNamespace(page_transfers=[object()]),
    )
    instance.output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["a", "b"], num_computed_tokens=[64, 128], resumed_req_ids=set(),
        ),
        num_scheduled_tokens={"a": 6, "b": 2},
        scheduled_spec_decode_tokens={"a": [5, 9, 2, 3, 4], "b": [6]},
    )
    return instance


@pytest.mark.parametrize("exception", [
    None, "eager", "not_resident", "host_copy", "new", "resumed",
    "partial_prefill", "mixed", "replay", "empty", "async_placeholders",
])
def test_defer_only_resident_draft_verification(connector, exception):
    output = connector.output
    rows = dict(connector.metadata.row_mirrors)
    command = connector.metadata.command
    if exception == "eager":
        connector._defer_hy4_draft_rows = False
    elif exception == "not_resident":
        connector.metadata.all_context_pages_resident = False
    elif exception == "host_copy":
        connector.metadata.host_block_copies = (object(),)
    elif exception == "new":
        output.scheduled_new_reqs = [object()]
    elif exception == "resumed":
        output.scheduled_cached_reqs.resumed_req_ids.add("b")
    elif exception == "partial_prefill":
        output.scheduled_cached_reqs.num_computed_tokens[1] = 127
    elif exception == "mixed":
        del output.scheduled_spec_decode_tokens["b"]
    elif exception == "replay":
        output.num_scheduled_tokens["b"] = 3
    elif exception == "empty":
        output.num_scheduled_tokens.clear()
        output.scheduled_spec_decode_tokens.clear()
    elif exception == "async_placeholders":
        output.scheduled_spec_decode_tokens["b"] = [-1]
    metadata = connector.build_connector_meta(output)
    assert metadata is connector.metadata
    assert metadata.command is command
    assert metadata.row_mirrors == ({} if exception in (None, "async_placeholders") else rows)
