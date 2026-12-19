# SPDX-License-Identifier: Apache-2.0
import io
import sys
from types import ModuleType

import pytest
import torch

from hcu_vllm_das import qwen4_dmtp, qwen4_ple_prefetch


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = []
        self.start_layer = self.end_layer = 0

    def forward(self, input_ids, positions, *args):
        return input_ids + positions


@pytest.mark.parametrize("order", ["dmtp", "ple", "dmtp ple", "ple dmtp"])
def test_qwen4_forward_aot_closure(monkeypatch, tmp_path, order):
    from torch._dynamo.aot_compile import AOTCompilePickler

    module = ModuleType("vllm.models.qwen4_exp.amd.model")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.Qwen4ExpForCausalLM = type("Target", (), {})
    module.Qwen4ExpForConditionalGeneration = type("Conditional", (), {})
    module.Qwen4ExpDecoderLayer = type("Layer", (), {"forward": lambda self: None})
    module.sp_all_gather = module.sp_shard = torch.clone

    # AOT guards require a module-level class. Restore all patched methods
    # and marker attributes between installation orders.
    module.Qwen4ExpModel = Model
    for name in ("__init__", "forward", "_hcu_pre_dmtp_forward",
                 "_hcu_pre_ple_forward", "_hcu_qwen4_dmtp_aux_patched"):
        monkeypatch.setattr(Model, name, getattr(Model, name, None), raising=False)
    for hook in order.split():
        if hook == "dmtp":
            qwen4_dmtp._patch_qwen4_target_aux_hidden_states()
        else:
            assert qwen4_ple_prefetch._patch_amd_model(module)
    AOTCompilePickler({}, io.BytesIO()).dump(Model.forward.__closure__)
    model = Model()
    assert model.forward(2, 3) == 5
    if "dmtp" in order:
        model._aux_hidden_state_layers = (1,)
        assert model.forward(2, 3) == (5, [5])
    if order == "dmtp ple":
        args = (torch.tensor([1, 2]), torch.tensor([3, 4]))
        with torch._dynamo.config.patch(enable_aot_compile=True):
            compiled = torch.compile(
                model.forward, fullgraph=True, dynamic=False, backend="eager"
            )
            artifact = compiled.aot_compile((args, {}))
            path = tmp_path / "model"
            artifact.save_compiled_function(str(path))
            restored = type(artifact).deserialize(
                path.read_bytes(), f_globals=model.forward.__globals__
            )
            torch.testing.assert_close(restored(model, *args), model.forward(*args))
