# v0.28.1 DSpark / DeepGEMM accuracy-CI triage

Date: 2026-11-29. PR553 head under investigation: `0de15e56`.
Environment: 10.16.1.30 (`nmz30`), container `zb_028_faban_torch_1129`,
BW1100 / gfx938; idle HCU1 for attention, HCU2 for native GEMM probes.

## CI failures and same-environment baseline

CI run 46217023654, on `0de15e562668594a5285e693c6c70610e2942c73`:

- gfx938 accuracy: **3 failed, 341 passed, 2 skipped, 1 deselected**.
  The failures are the DSpark Q7/noncausal case and the two masked channel
  FP8 DeepGEMM shapes (K7168/N4096 and K2048/N7168).
- gfx936 accuracy: **1 failed, 116 passed, 2 deselected**, the same DSpark
  Q7/noncausal case. Its different mismatch count is not a fourth issue.
- JUnit confirms all **66** PR553 FP8 PA cases pass on gfx938 without skips.
  That result does not make the full CI green.

The original target base `f789800ede5cd7ae095295423f199704dc922a11`
was separately extracted and executed against the same installed native
libraries. The exact four original targeted cases yield **3 failed,
1 passed, 59 deselected** (22.66 s), reproducing both GEMM failures and the
DSpark failure. This is an actual baseline run, not just git-blame evidence.

## DSpark: the vendor comparison was the wrong oracle

The first assert fails before Graph capture. For Q7/causal=False, both base
and head enter the existing stride-aware B16 prefix kernel and agree with
an independent FP32 noncausal paged-attention oracle. Native dense direct PA
instead produces the causal result even when causal=False is supplied.

Same-input numerical probe, tolerance atol=0.01 / rtol=0.01:

| Path, Q7 noncausal | max absolute error vs noncausal FP32 | mismatches |
| --- | ---: | ---: |
| base strided-prefix | 0.00597835 | 0 |
| head strided-prefix | 0.00597835 | 0 |
| native dense direct PA | 3.86301327 | 16016 |

The native direct-PA output matches the opposite, causal oracle with maximum
error 0.00806666 and zero mismatches. Supplying causal=True or False gives
the same native direct-PA output in this probe. Q8/causal=True agrees with
FP32 for both the plugin and vendor paths.

The test now gathers the logical pages and explicitly computes GQA logits,
bottom-right causal masking (only when requested), softmax and PV in FP32.
It does not use another native path as the expected value. The original
0.01/0.01 tolerances remain unchanged. There is no production attention
change, causal-flag coercion, or skipped noncausal coverage.

Coverage expands to NHD and HND, noncontiguous caller-owned output and
untouched interleaved output lanes. Graph replay changes Q, V, page IDs and
sequence lengths, then recomputes the independent reference outside capture.
The four targeted numerical / replay tests **pass** (22.29 s).
This local replay qualification is gfx938; gfx936 needs the remote CI rerun.

## DeepGEMM: unresolved native pair32-v2 channel-scale failure

Installed provider:
`deepgemm 2.1.0+dtk2610.torch2110.2611272031.g4e2ded`.
Torch 2.11.0, HIP 7.2.26365. On gfx938 the public masked FP8 API selects
`pack_fp8_weight_pair32_v2` and the pair32-v2 native operation, default
MODE1001. The standalone reproducer imports only Torch and DeepGEMM, not
vLLM or the plugin.

The original cases reproduce the CI mismatch counts and maxima:

- K7168/N4096: 164 / 32768 elements outside the original tolerance;
  maximum absolute error 0.46041727.
- K2048/N7168: 271 / 57344 elements outside the original tolerance;
  maximum absolute error 0.30820453.

Additional diagnostics narrow the issue to the v2 scale handling, without
claiming to identify the faulty native instruction:

- Selected failing columns agree between GPU FP32 and CPU FP64 references;
  the GEMM disagreement is not explained by reference-matmul rounding.
- In one failure, a 32-channel tile has nearly constant wrong multiplicative
  gains across active rows. Unit weight scales remove the discrepancy.
- Changing expected-M hints does not fix the original failure. Changing
  allocation/capacity/scale storage can move or remove the failing tile;
  a passing rerun with a different allocation is not a valid resolution.
- The legacy pair32 pack+kernel control is accurate on both tested shapes.
  MODE1002 still fails both shapes in fresh-process reproductions with the
  original allocations (164 and 271 mismatches respectively); MODE1000
  is unsupported by this provider. A mode switch is not a valid fix.
  These are diagnostic controls, not production routing qualification.

The two original native-DeepGEMM assertions remain unchanged and remain hard
failures. This revision does not loosen tolerances, xfail/deselect them, or
silently change DeepEP weight layouts/default kernels merely to make CI
pass. The native provider needs a corrected build/configuration or a
separately qualified compatibility policy. Until then the full accuracy CI
is not considered passing, even after the DSpark reference correction.

## Final local regression results

After the oracle correction, on the same gfx938 device/provider:

| Suite | Result |
| --- | --- |
| Runtime/layout, E4M3 dtype and CI-selector tests, devices hidden | **519 passed**, 14 warnings, 11.62 s |
| DSpark independent FP32 numerical and changed-input Graph tests, NHD/HND | **4 passed**, 47 deselected, 22.29 s |
| Kernel accuracy + unified AITER MoE + PR553 FP8 PA tests | **2 failed, 141 passed, 2 skipped**, 14 warnings, 32.98 s |

The remaining two failures in the wider suite are exactly the unchanged native
DeepGEMM shapes above. Its mismatch counts vary with allocator state; the
fresh-process reproductions provide the stable original counts. JUnit confirms
all four corrected DSpark cases and all 66 PR553 PA cases pass in this run.

The source snapshot uses the container's already-installed `hcu_ops.so` via a
symlink; Python source is the PR snapshot, while Torch/FlashAttention/DeepGEMM
and the native extension remain unchanged. An earlier snapshot-only run had
an extra E5M2 `ModuleNotFoundError` because that shared library was not included
in a git archive. Adding the installed extension resolves it without source
changes. Snapshot shell scripts were normalized to LF before the CPU run;
repository shell scripts were not modified.

No service/model smoke is rerun for this test-only revision. The earlier
`0de15e56` model checks remain historical evidence, not new CI results.
The complete remote CI still needs rerunning, and the native GEMM failures
remain an explicit blocker to claiming a green full accuracy run.

## Evidence and reproduction

Remote logs, source snapshots, standalone scripts, FP32/FP64 diagnostics and
random-input tensor captures are retained under `/tmp/mr553-ci-r3-20261129`.
No model weights or private user prompts are included in the reproducers.

```bash
# Unmodified baseline: expected 3 failed / 1 passed on this provider.
cd /tmp/mr553-ci-r3-20261129/baseline
HIP_VISIBLE_DEVICES=1 VLLM_PLUGINS=hcu PYTHONPATH=$PWD python -m pytest \
  tests/accuracy/test_hcu_kernel_accuracy.py \
  tests/accuracy/deepseek_v4_dspark_ops_cases.py \
  -k 'qwen3_dspark_vendor or masked_channel_fp8' -q

# Corrected DSpark test, strict original tolerance.
cd /tmp/mr553-ci-r3-20261129/source
HIP_VISIBLE_DEVICES=1 VLLM_PLUGINS=hcu PYTHONPATH=$PWD python -m pytest \
  tests/accuracy/test_hcu_kernel_accuracy.py -k qwen3_dspark_vendor -q

# Standalone native reproduction; failure is intentionally not swallowed.
HIP_VISIBLE_DEVICES=2 python ../deepgemm_fp8_scale_repro.py \
  --hidden 7168 --output-size 4096
HIP_VISIBLE_DEVICES=2 python ../deepgemm_fp8_scale_repro.py \
  --hidden 2048 --output-size 7168
```
