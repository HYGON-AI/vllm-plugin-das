"""Fresh-process Core cache/Torch AOT witness; FX CPU backend, not GPU kernels."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import torch
from torch._dynamo.aot_compile import aot_compile_fullgraph
from torch._dynamo.aot_compile_types import SerializableCallable
from torch._dynamo.hooks import Hooks

from hcu_vllm_das import environment, gdn_decode
from tests.vllm033 import test_gdn_decode as contracts
from vllm import envs
from vllm.compilation.caching import aot_compile_hash_factors
from vllm.compilation.decorators import _model_hash_key, _try_load_aot_compiled_fn
from vllm.config import DeviceConfig, VllmConfig


class FXCallable(SerializableCallable):
    def __init__(self, graph):
        self.graph = graph

    def __call__(self, *args, **kwargs):
        return self.graph(*args, **kwargs)

    def finalize_loading(self, config):
        pass  # FX has no deferred device artifacts.

    @classmethod
    def serialize_compile_artifacts(cls, fn):
        return pickle.dumps(fn.graph)

    @classmethod
    def deserialize_compile_artifacts(cls, data):
        return cls(pickle.loads(data))


class PolicyModel(torch.nn.Module):
    _is_encoder = False

    def __init__(self):
        super().__init__()
        self.vllm_config = VllmConfig(device_config=DeviceConfig("cpu"))
        self.compilation_config = self.vllm_config.compilation_config
        self.compilation_config.dynamic_shapes_config.evaluate_guards = False

    def forward(self, x):
        if environment.gdn_core_fused_mtp_allowed():
            return x + 1
        return x - 1


def main():
    cache, backend, legacy = sys.argv[1:]
    os.environ["VLLM_HCU_GDN_PREFILL_BACKEND"] = "triton"
    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    os.environ["VLLM_HCU_GDN_DECODE_BACKEND"] = backend

    def missing(name):
        raise ModuleNotFoundError(name=name)

    _, modules = contracts._make_fake_core([])
    gdn_decode.install(importer=modules.__getitem__,
                       aiter_importer=missing, boltops_importer=missing)
    environment.register_compile_factors(envs)
    if legacy == "legacy":
        envs.environment_variables["VLLM_HCU_DAS_GDN_MODEL_ROUTING"] = lambda: "qwen-gdn-model-v3"
    model = PolicyModel()
    factors = aot_compile_hash_factors(model.vllm_config)
    factors.append(_model_hash_key(model.forward))
    key = hashlib.sha256(str(factors).encode()).hexdigest()
    path = Path(cache) / key / "model"
    hit = path.exists()
    x = torch.tensor([1., 4.])
    if hit:
        compiled = _try_load_aot_compiled_fn(model, str(path))
        assert compiled is not None, "Core must load the saved artifact, not retrace"
    else:
        compiled = aot_compile_fullgraph(model.forward, ((x,), {}), hooks=Hooks(),
                                        backend=lambda graph, _: FXCallable(graph), dynamic=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        compiled.save_compiled_function(str(path))
    result = compiled(model, x)
    expected = x + 1 if backend == "triton" else x - 1
    correct = torch.equal(result, expected)
    assert correct or (legacy == "legacy" and hit and backend == "triton")
    print("GDN_AOT_RESULT=" + json.dumps({"backend": backend, "legacy": legacy,
          "key": key, "hit": hit, "correct": correct, "output": result.tolist(),
          "cuda_initialized": torch.cuda.is_initialized()}))


if __name__ == "__main__":
    main()
