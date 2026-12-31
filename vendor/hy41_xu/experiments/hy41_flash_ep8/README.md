# Hy4.1 Flash per-channel INT4/FP8 on one 8-HCU node

This experiment runs the prefill and decode roles separately. Both use the same
per-channel Hy4.1 Flash checkpoint. There is no KV transfer between the two
servers. Use one role at a time on the eight devices.

| Role | Parallelism | Expert backend | Engram storage | Graph mode |
| --- | --- | --- | --- | --- |
| P | TP1 PCP8 EP8 | DeepGEMM MegaMoE | Shared BF16 host tables | PIECEWISE |
| D | TP1 DP8 EP8 | DeepEP LL and DeepGEMM | Two adjacent BF16 hash heads per rank | FULL_AND_PIECEWISE |

## Requirements

Use the HCU vLLM 0.33.0 runtime with the adapter extension and native kernels
described in the [adapter guide](../../adapter_extension/README.md). The
reference builds were vLLM `0.33.0+dtk2610.torch2130.2612071457.g3e7a4f`
and DeepGEMM `2.1.0+dtk2610.torch2130.2612111218.g1b0abc`. Use a
checkpoint produced by the Hy4.1 Flash per-channel INT4/FP8 conversion in
[one-click-quant](https://github.com/WenQ7/one-click-quant).
The source checkpoint and the matching tokenizer must be present locally.

The optional [Core patch](core-v0.33.0.patch) is tied to that vLLM build. It
includes the global PCP cache-write backport, DP8 target warm-up barriers,
and explicit all-padding input for the graph recording pass. Apply it to a
fresh private copy of Core. The installed package stays unchanged. Use LF
line endings so the reviewed planner digest matches.

Run these commands from the plugin repository root in the prepared environment.

```bash
set -eu
export MODEL=/models/Hy4.1-flash-INT4-PerChannel
export EXP="$PWD/experiments/hy41_flash_ep8"
export OVERLAY="$(mktemp -d)"
CORE="$(python -c 'import importlib.util as u; print(next(iter(u.find_spec("vllm").submodule_search_locations)))')"
cp -a "$CORE" "$OVERLAY/vllm"
(
    cd "$OVERLAY"
    git -c core.autocrlf=false apply --check "$EXP/core-v0.33.0.patch"
    git -c core.autocrlf=false apply "$EXP/core-v0.33.0.patch"
)
export PYTHONPATH="$PWD/adapter_extension/src:$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

## Running a role

```bash
# Prefill on localhost port 31556
python "$EXP/serve.py" p 256k "$MODEL"

# After stopping P, start decode on localhost port 31558
python "$EXP/serve.py" d 256k "$MODEL"
```

Replace `256k` with `1m` for the longer context. The launcher creates a
temporary HF configuration and leaves the weights and original config
unchanged. P starts its own shared table owner. Allow sufficient host RAM
for the full BF16 tables. D reserves 74 GiB of KV cache per device. The
single-client replay entry point uses prompt affinity to route exact prompt
repeats to the previous DP rank when it has room.

| Profile | Model limit | Input | D output | Draft tokens | Synthetic acceptance length |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256k | 262144 | 103680 | 848 | 5 | 4.4575 |
| 1m | 1048576 | 306688 | 524 | 5 | 4.042 |

**Benchmark only.** D uses synthetic acceptance for DFly 2.1. The targets
are 69.15% and 60.84%. Do not use this mode for accuracy evaluation or
claim the measured acceptance as natural acceptance. Use a separate
vLLM 0.24.0 pdbench client and keep its request bodies intact.

## Implementation and checks

- The launcher explicitly enables `HCU_HY41_MIXED_CHANNEL` and
  `HY41_NATIVE_EXPERT_INT8`. Only the routed-expert copy of the quantization
  metadata switches activation quantization from FP8 to per-token INT8.
  The dense projections use FP8 activation quantize/dequantize and BF16 GEMM.
- The draft uses fuse012, anchor sampling, a private FP8 output projection
  and INT4 logit correction. The experiment uses five draft tokens with
  adaptive verification disabled.
- D excludes padded token rows before low-latency expert dispatch and
  keeps the finite-value checks for real inputs. The fixed CPU expert map
  is used during loading only. Graph warm-up synchronizes target ranks
  outside graph capture. The dense draft does not join expert collectives.
- EP8 Engram exchanges the 16 hash columns in adjacent pairs, including
  ranks with no live rows. The Gloo test compares output against full-table
  lookup for all four layers.

```bash
python -m pytest -q tests/vllm033/test_hy41_flash_ep8.py \
    tests/vllm033/test_hyv4_flash_static_loader_cpu.py \
    tests/vllm033/test_hyv4_flash_ep_dfly_graph.py \
    tests/vllm033/test_hyv4_flash_engram_ep16.py
OMP_NUM_THREADS=1 python "$EXP/check_engram.py"
```
