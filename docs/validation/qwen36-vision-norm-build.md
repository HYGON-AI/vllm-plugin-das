# Build and verify the optional gfx936 vision LayerNorm kernel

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
