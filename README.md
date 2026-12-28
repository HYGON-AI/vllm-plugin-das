# vLLM HCU Plugin — v0.36.0

[English](README.md) | [简体中文](README.zh-CN.md)

The `main` branch targets official vLLM 0.36.0. It provides HCU optimizations
through `adapter-das`. Build the independent project in
[`adapter_extension/`](adapter_extension/); its distribution is
`hcu-vllm-das-plugin` and its Python package is `hcu_vllm_das`.

## Compatibility and ownership

The target is the epoch-zero vLLM 0.36 release line, including patch,
prerelease, development, postrelease and local build suffixes. Package and
upstream metadata live in
[`version.py`](adapter_extension/src/hcu_vllm_das/version.py).
Passing release admission does not validate the native ABI or a model.

- vLLM owns models, scheduling, allocation and official execution interfaces.
- Adapter (host `hcu-adapter`, kernel `sgl-kernel`, package `hcu_adapter`) owns
  real HCU identity,
  runtime admission, platform/general entry points and process health.
- This Plugin uses `hcu_adapter.extensions` for optional RMSNorm,
  FlashAttention, SlimQuant and AITER INT8 expert providers. AITER INT8 uses
  Core's public backend registry; Core retains quantization selection, weight
  loading, model routing and MoE runner/reductions. Each provider has separate
  prerequisites and acceptance gates; historical private overrides remain retired.

The Plugin distribution version is `0.36.0`, aligned with the vLLM release
line. The retained repository-root `vllm_hcu` source is the legacy vLLM 0.28.1
development reference. Root `setup.py` rejects builds before importing Torch
and points to `./adapter_extension`; it must not produce a legacy wheel on
this branch. Use the original release branch for historical builds.

## Build and install

Prepare ABI-matched DTK PyTorch, Triton and the required vendor libraries in
an isolated environment. Place the three prerequisite wheels in `/wheels` as described below. Run from the repository root.

```bash
python3 -m pip wheel --no-deps --no-build-isolation \
  --wheel-dir ./dist ./adapter_extension
python3 -m pip install --no-deps --no-index --find-links /wheels 'vllm==0.36.0'
python3 -m pip install --no-deps /wheels/sgl_kernel-*.whl /wheels/hcu_adapter-*.whl
python3 -m pip install --no-deps ./dist/hcu_vllm_das_plugin-0.36.0-*.whl
vllm --version
```

Use a matching pair of `sgl-kernel` and `hcu-adapter` wheels from
[Adapter main](https://github.com/HYGON-AI/adapter-das/tree/main). Place them
and one DTK-compatible vLLM wheel in `/wheels` before installation. The
vLLM version pin accepts a local build suffix.

## Serving and validation

Replace the path with your local checkpoint. Stop the Python service before
starting the second command, which requires a vLLM wheel with the Rust frontend.
Both frontends use the standard vLLM entry point and automatic plugin discovery.

```bash
vllm serve /models/Qwen3-8B
```

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve /models/Qwen3-8B
```

Run source checks from the repository root. Select [device and multi-GPU
tests](tests/vllm036/) from the [CI map](.github/configs/hcu-test-map-v036.json).
Check the installed wheel, model accuracy and graph dispatch separately.

```bash
python3 tools/run_v036_ci.py --tier source --junit source.xml
```

See the [Plugin guide](adapter_extension/README.md),
[upstream-first upgrade skill](skills/upgrading-vllm-hcu-upstream-first/SKILL.md)
and [review checklist](skills/vllm-hcu-mr-review/SKILL.md).
Results for earlier releases are historical evidence only.

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
