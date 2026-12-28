# Exact vision FC2 padding candidate

Both padding paths default to off. Set `VLLM_HCU_VISION_GELU_QUANT=1` before
model loading and choose one path.

- For ordinary FC2 padding, set `VLLM_HCU_VISION_FC2_PADDING=1`.
- For split padding with the fused residual, set
  `VLLM_HCU_VISION_FC2_PADDING=0`, `VLLM_HCU_VISION_FC2_SPLIT_PADDING=1`,
  `VLLM_HCU_VISION_BIAS_GELU_QUANT=1` and `VLLM_HCU_VISION_BIAS_RESIDUAL=1`.

For the qualified TP1 dynamic symmetric SlimQuant W8A8 vision RowParallelLinear
with weight [1152,4304], emit 48 zero INT8 values from the existing GELU/quant
kernel and consume K4352 with the same native LightOp GEMM. The real operands,
FP32 scale, BF16 intermediate rounding and post-GEMM bias are unchanged.
Unsupported types, schemes and layouts or a disabled master switch keep the
original path. Local and global forward hooks and pre-hooks prevent bypassing
the affected modules. Optional LayerNorm fusion falls back to the original
module when the native library is unavailable.

The vision patches check the forward methods that fusion would skip on the
vision block, attention, GELU, FC1, FC2, QKV, rotary embedding, the attention
output projection and LayerNorm.
An instance override or a changed class method keeps the affected module call.
An FC2 callable without an instance dictionary also takes the safe fallback.
Both rotary paths require the original HIP method bound to the current rotary
module. The gfx936 linear paths require both the quantization scheme and the
linear method to accept prequantized inputs.

Both MLP adapters forward positional and keyword arguments to an existing
wrapper, including arguments supplied by a PyTorch pre-hook. This also
applies when GELU fusion is disabled. For other modules, use `functools.wraps`
for preinstalled decorators or install plain replacements after the patches.
Install customizations before compilation or graph capture. If a binding
changes later, start a fresh worker to rebuild compiled graphs and captures.
Calling `torch.compile` again can reuse a graph with the old method binding.

## Cache lifetime and reloads

Each eligible weight Parameter owns its padded copy from first use until
release. Each INT8 copy costs 1,152 × 4,352 = 5,013,504 bytes, about 129 MiB
for 27 layers. The layer remembers the worker's sleep policy across weight
replacement. Sleep mode disables both padding paths because a forward pass
would allocate those copies outside the worker's weights pool. It also leaves
Core's default loader untouched. Unpadded residual fusion remains eligible
when both padding flags are off.

The eager guard rechecks the loader binding. A layer can retain its own
`weight_loader` or `weight_loader_v2`. The verified TP1 SlimQuant W8A8
Triton path can also replace a weight that had one of these loaders. When
GELU quantization, custom quantized GEMM and padding are enabled, the plugin
wraps Core's `default_weight_loader` if the final contiguous Parameter has
either no loader attribute or that exact default. Outside this verified path,
a missing loader disables padding. A loader set to `None` or a foreign
callable also disables padding.

Tracked loaders refresh existing copies in place. V1 and V2 runner reloads
and worker `finish_weight_update` also refresh them after direct writes that
bypass loaders. The refresh runs under `torch.inference_mode()`, copies the
first 4,304 columns and zeros the last 48 while preserving captured addresses.
Pointer and version checks alone cannot detect all writes through `.data` or
to inference tensors. Use the supported reload APIs and order updates before
inference or graph replay. Recapture after replacing a Parameter, changing
the loader binding or moving the allocation to another device.

## Regression coverage

The CPU tests in `tests/runtime_patch/test_vision_fc2_padding.py`,
`test_vision_default_loader.py` and `test_vision_padding_reload.py` isolate
loader and reload code from device registration. They check dispatch, cache
lifetime, same-address updates and refresh outside the inference context.

On gfx936, run `python -m pytest -q tests/kernels/test_vision_fc2_padding_kernel.py`
to compare graph replay after reload with unpadded GEMM for both routes.
On a real worker, check outputs, resident memory and KV capacity after the
first forward, sleep, wake and weight update. Verify that sleep mode keeps
both padding paths inactive.

For ordinary padding, `VLLM_HCU_VISION_FC2_PADDING_AUDIT=1` compares the MLP
output with unpadded prequantized FC2 on actual activations. Disable the audit
for timed runs.

## Optional LayerNorm build

Use a clean checkout in the DTK gfx936 build environment with the target
PyTorch installation. Set HIPCC if hipcc is outside /opt/dtk/bin. Run the
following from the repository root before building the wheel.

```sh
python tools/build_vision_norm_quant.py
python -m pip wheel . --no-build-isolation --no-deps -w dist
python -m zipfile -l dist/vllm_hcu-*.whl | grep 'ops/_vision_norm_quant_gfx936.so'
```

Install this wheel in a fresh gfx936 runtime with the matching LightOp and
PyTorch versions. Run from outside the checkout to exercise the installed
package. Set SRC to the absolute checkout path.

```sh
python -c 'from vllm_hcu.ops.vision_layer_norm_quant import _library; _library()'
site=$(python -c 'import pathlib, vllm_hcu; print(pathlib.Path(vllm_hcu.__file__).parents[1])')
PYTHONPATH="$site:$SRC" python -m pytest --noconftest --import-mode=importlib -m hcu "$SRC"/tests/kernels/test_vision*.py
```

The library is optional. Without it the worker falls back to the original
LayerNorm and native-only tests skip. A build intended to provide this
optimization must pass the explicit library load check before running tests.
Use a fresh build directory for each target to avoid packaging stale binaries.
