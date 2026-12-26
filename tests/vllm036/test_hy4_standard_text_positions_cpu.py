"""Owned-state lifecycle checks; no HCU/full-model qualification claim."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[2] / (
    "adapter_extension/src/hcu_vllm_das/models/hy4_standard/pcp_model_state.py"
)


def state_class(*, enabled=True):
    class NativeState:
        def __init__(self, config):
            self.model_config = config
            self.rope_state = (
                None if config.native_dims is None else NS(
                    num_dims=config.native_dims,
                    get_positions=lambda n: torch.zeros((config.native_dims, n), dtype=torch.long),
                )
            )
            self.prompt_embeds_state = None
            self.added = []

        def add_request(self, index, data):
            self.added.append((index, data))

        def prepare_inputs(self, batch, req_states):
            return {} if self.rope_state is None else {"positions": batch.positions}

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            return {"existing": True}

    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    namespace = {
        "DefaultModelState": NativeState,
        "HYV4PCPProducerManager": type("Manager", (), {}),
        "custom_ops_enabled": lambda: enabled,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["HYV4PCPProducerModelState"]


def config(*, image=0, video=0, prompt_embeds=False, missing_mm=False, native_dims=3):
    limits = {"image": image, "video": video}
    return NS(
        multimodal_config=None if missing_mm else NS(get_limit_per_prompt=limits.__getitem__),
        enable_prompt_embeds=prompt_embeds,
        native_dims=native_dims,
    )


def test_text_only_producer_reuses_native_positions_with_original_three_planes():
    state = state_class()(config())
    assert state.rope_state is None
    manager = NS(local_layout=None)
    state._hy4_pcp_manager = manager
    batch = NS(positions=torch.tensor([79040, 79041, 84998, 84999, 0]))
    result = state.prepare_inputs(batch, None)["positions"]
    assert torch.equal(result, batch.positions.expand(3, -1))
    assert result.untyped_storage().data_ptr() == batch.positions.untyped_storage().data_ptr()


def test_live_text_batch_is_validated_but_not_partitioned_twice():
    state = state_class()(config())
    batch = NS(positions=torch.tensor([17, 18, 71, 72, 0]))
    calls = []

    def validate(actual):
        assert actual is batch
        calls.append(actual)
        return NS(), NS(select=lambda *a, **kw: pytest.fail("already local positions"))

    state._hy4_pcp_manager = NS(local_layout=object(), require_live_batch=validate)
    result = state.prepare_inputs(batch, None)["positions"]
    assert calls == [batch] and torch.equal(result, batch.positions.expand(3, -1))


def test_text_profile_keeps_original_three_dimensional_dummy_contract():
    state = state_class()(config())
    result = state.prepare_dummy_inputs(2, 11)
    assert result["existing"] is True
    assert result["positions"].shape == (3, 11)


@pytest.mark.parametrize("changes", [{"image": 1}, {"video": 1},
                                    {"prompt_embeds": True}, {"missing_mm": True}])
def test_media_and_unqualified_config_keep_native_rope(changes):
    assert state_class()(config(**changes)).rope_state is not None


def test_master_disabled_keeps_native_rope():
    assert state_class(enabled=False)(config()).rope_state is not None


@pytest.mark.parametrize("dims", [None, 4])
def test_native_non_three_plane_state_retains_original_contract(dims):
    state = state_class()(config(native_dims=dims))
    assert not state._hy4_text_positions
    assert state.prepare_dummy_inputs(1, 5) == {"existing": True}


def test_unexpected_media_rejected_before_native_state_mutation():
    state = state_class()(config())
    data = NS(mm_features=[NS(modality="image")])
    with pytest.raises(ValueError, match="text-only"):
        state.add_request(0, data)
    assert state.added == []


def test_text_request_and_slot_reuse_still_reach_native_state():
    state = state_class()(config())
    for index in [0, 3, 0]:
        state.add_request(index, NS(mm_features=[]))
    assert [i for i, _ in state.added] == [0, 3, 0]


def test_media_enabled_retains_native_add_request():
    state = state_class()(config(image=1))
    data = NS(mm_features=[NS(modality="image")])
    state.add_request(0, data)
    assert state.added == [(0, data)]
