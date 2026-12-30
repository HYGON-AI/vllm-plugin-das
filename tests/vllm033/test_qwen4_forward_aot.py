# SPDX-License-Identifier: Apache-2.0
import io
import sys
from types import ModuleType

import pytest
import torch
from hcu_vllm_das import qwen4_aux, qwen4_ple_prefetch


class Config:
    hc_count = 2
    hidden_size = 1


class Mixer:
    def mix(self, x):
        return x, x[:, :1], None


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = []
        self.start_layer = self.end_layer = 0

    def embed_input_ids(self, x):
        return x.view(-1, 1)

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
    names = ["__init__", "forward"]
    if "dmtp" in order:
        names += [
            "_hcu_pre_dmtp_forward",
            "_hcu_qwen4_dmtp_aux_patched",
            "_aux_hidden_state_layers",
            "supports_aux_hidden_states_over_pp",
        ]
    if "ple" in order:
        names += ["_hcu_pre_ple_forward"]
    for name in names:
        monkeypatch.setattr(Model, name, getattr(Model, name, None), raising=False)
    if "ple" in order:
        delattr(Model, "_hcu_pre_ple_forward")
    for hook in order.split():
        if hook == "dmtp":
            qwen4_aux._install_model()
        else:
            assert qwen4_ple_prefetch._patch_rocm_model(module)
    AOTCompilePickler({}, io.BytesIO()).dump(Model.forward.__closure__)
    model = Model()
    assert model.forward(2, 3) == 5
    if "dmtp" in order:
        model._aux_hidden_state_layers = (0,)
        model._hcu_aux_source = "hc_mix"
        model.config = Config()
        model.use_hc_sequence_parallel = False
        model.hyper_connection_mixer = Mixer()
        x = torch.tensor([2])
        torch.testing.assert_close(model.forward(x, x), (x[:, None], [x[:, None]]))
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
