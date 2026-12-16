"""Offline HCU compilation of the gated DFly RMS pair, no service, no device."""
import importlib.util
import os
from pathlib import Path
os.environ['ROCR_VISIBLE_DEVICES'] = ''
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

src = Path(__file__).with_name('dfly_rms_pair.py')
if not src.exists():
    src = Path(__file__).resolve().parents[4]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/dfly_rms_pair.py'
spec = importlib.util.spec_from_file_location('dfly_rms_pair', src)
fused = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fused)
fn = fused._rms_pair
signature=dict(zip(fn.arg_names, ['*bf16']*5+['i32', 'i32', 'fp32', 'constexpr', 'constexpr'], strict=True))
obj = triton.compile(
    ASTSource(fn, signature, constexprs={'DIM': 3072, 'BLOCK': 4096}),
    target=GPUTarget('hip', 'gfx938', 64), options={'num_warps': 4})
print(obj.metadata.target, obj.metadata.name, obj.metadata.num_warps, sorted(obj.asm))
