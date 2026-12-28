"""Use inherited Core runner algorithms with a private graph-manager factory."""

from types import FunctionType

from hcu_adapter.infra.native_namespace import bind_native

from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from .dsv4_graph import scoped_factory


class CaptureIntentManager(CudaGraphManager):
    def capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs",
                stream=None):
        return super().capture(scoped_factory(create_forward_fn), progress_bar_desc,
                               stream=stream)


class HcuV4GraphManager(ModelCudaGraphManager, CaptureIntentManager):
    pass


def _initialize_with_private_factory():
    original = GPUModelRunner.initialize_kv_cache
    if (not isinstance(original, FunctionType)
            or original.__globals__.get("ModelCudaGraphManager") is not ModelCudaGraphManager
            or "ModelCudaGraphManager" not in original.__code__.co_names):
        raise RuntimeError("Core V2 runner no longer exposes the inspected manager factory")
    return bind_native(original, {"ModelCudaGraphManager": HcuV4GraphManager})


class HcuV4ModelRunner(GPUModelRunner):
    initialize_kv_cache = _initialize_with_private_factory()
