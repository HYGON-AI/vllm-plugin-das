"""Check cold metadata and initialized Torch/compile dispatch with CPU tensors.

Run only in a CPU container without accelerator device nodes. GPU APIs are
injected; this verifies Python/graph behavior, not GPU execution performance.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument('--baseline', type=Path, required=True)
parser.add_argument('--candidate', type=Path, required=True)
args = parser.parse_args()
if Path('/dev/kfd').exists() or Path('/dev/dri').exists():
    raise RuntimeError('This test must not receive accelerator device nodes')

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


old = load('metadata_compile_baseline', args.baseline)
new = load('metadata_compile_candidate', args.candidate)
originals = {name: getattr(torch.cuda, name) for name in (
    'is_initialized', 'current_device', 'get_device_name')}
hip_calls = []


def hip_device(pointer):
    hip_calls.append('hipGetDevice')
    pointer._obj.value = 3
    return 0


def hip_name(buffer, length, device):
    hip_calls.append('hipDeviceGetName')
    buffer.value = b'CPU-test-HCU'
    return 0


runtime = SimpleNamespace(hipGetDevice=hip_device, hipDeviceGetName=hip_name)
old._runtime = new._runtime = lambda: runtime
checks = []
baseline_graph_error = None
try:
    torch.cuda.is_initialized = lambda: False

    def forbidden(*_args, **_kwargs):
        raise AssertionError('Cold metadata touched a Torch device API')

    torch.cuda.current_device = torch.cuda.get_device_name = forbidden
    assert new.current_device() == 3
    assert new.device_name(3) == 'CPU-test-HCU'
    assert hip_calls == ['hipGetDevice', 'hipDeviceGetName']
    checks.append('before_initialization_uses_metadata_without_torch_device_api')

    torch.cuda.is_initialized = lambda: True
    torch.cuda.current_device = lambda: 7
    torch.cuda.get_device_name = lambda device=None: 'CPU-test-Torch-device'
    hip_calls.clear()
    assert new.current_device() == 7
    assert new.device_name(7) == 'CPU-test-Torch-device'
    assert not hip_calls
    checks.append('after_initialization_uses_canonical_torch_without_ctypes')

    def old_function(tensor):
        return tensor + old.current_device()

    def new_function(tensor):
        return tensor + new.current_device()

    tensor = torch.tensor([1.0, 2.0], device='cpu')
    torch._dynamo.reset()
    try:
        torch.compile(old_function, backend='eager', fullgraph=True)(tensor)
    except Exception as error:
        baseline_graph_error = type(error).__name__ + ': ' + str(error)
    assert baseline_graph_error is not None, 'Expected ctypes fullgraph baseline to fail'
    assert any(word in baseline_graph_error.lower() for word in ('ctypes', 'c_int', 'carg')), baseline_graph_error
    checks.append('previous_current_device_ctypes_path_fails_fullgraph')

    torch._dynamo.reset()
    result = torch.compile(new_function, backend='eager', fullgraph=True)(tensor)
    assert torch.equal(result, tensor + 7)
    assert not hip_calls
    checks.append('candidate_current_device_passes_fullgraph_on_cpu')
finally:
    for name, value in originals.items():
        setattr(torch.cuda, name, value)

print(json.dumps(dict(passed=True, checks=checks, baseline_graph_error=baseline_graph_error,
    gpu_devices_present=False, gpu_values_injected=True, tensor_device=str(tensor.device),
    torch_version=torch.__version__, scope='CPU dispatch/fullgraph validation only'), indent=2))
