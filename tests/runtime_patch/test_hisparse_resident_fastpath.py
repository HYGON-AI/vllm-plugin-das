"""Run the actual Triton resolver body in the CPU interpreter."""
import os
from pathlib import Path
import subprocess
import sys


def test_hisparse_resident_fastpath_interpreter_differential():
    code = r'''
import torch
def forbidden(*a, **k):
    raise AssertionError('CPU interpreter test touched an accelerator')
torch.cuda._lazy_init = forbidden
torch.cuda.current_device = forbidden
from test_hisparse_triton_ops import resident_resolver
from vllm_hcu.hisparse.triton import reference, kernels
for case in ('resident', 'padding', 'host_hole', 'missing_state'):
    args = resident_resolver(case)
    expected = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in args.items()}
    reference.resolve_residency(**expected)
    kernels._device_resolve(args)
    for name in ('hot_indices', 'attention_indices', 'device_global_indices',
                 'lru_slots', 'valid_counts', 'swap_counts', 'stats'):
        assert torch.equal(args[name], expected[name]), (case, name)
    for row, count in enumerate(expected['swap_counts'].tolist()):
        for name in ('swap_host_physical_rows', 'swap_device_physical_rows'):
            assert torch.equal(args[name][row, :count], expected[name][row, :count])
'''
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, TRITON_INTERPRET='1', HIP_VISIBLE_DEVICES='',
               CUDA_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
               VLLM_PLUGINS='__disabled__', OMP_NUM_THREADS='4',
               PYTHONPATH=os.pathsep.join((str(root), str(Path(__file__).parent))))
    result = subprocess.run([sys.executable, '-c', code], env=env, cwd=root,
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
