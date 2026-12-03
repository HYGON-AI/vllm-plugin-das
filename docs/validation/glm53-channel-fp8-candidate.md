# GLM TP8 channel-FP8 candidate (not release-qualified)

The source-bound 20261203_150739 service reached MoE construction and failed
Core's AITER current-device gate. Enabling two ROCm variables cannot qualify
HCU as CDNA or select a compatible weight layout. Core/native platform identity
and the global AITER helpers remain unchanged.

The Plugin composes Core's GLM DSA and MTP models through ModelRegistry. Only the
private CT routed-expert method for the audited TP8 H6144/I2048/E256/top8 shape
uses the new leaf; ordinary Linear loaders and all model/TP/attention logic stay
Core-owned. Non-FP8 methods delegate unchanged. This candidate is limited to real
gfx938, BF16 gated SiLU, TP8/PP1/DP1/PCP1 without EP/EPLB or custom SwiGLU.
It uses public AITER get_config/shuffle/run APIs and the actual vendor MOE_C
configuration; no hand-picked solution ID, layout fallback or architecture alias.

Known MOE_C FP8 packing depends on PADDED_K, not execution MODE or M tile.
Unknown packing keys remain strict. The actual vendor CPU shuffle produced
identical bytes at token counts 1/16/128/16384; common interface source contracts
passed. This is not GPU GEMM, full prefill, precision or performance evidence.

Independent extension: das_hcu_glm53_fp8 / glm53-channel-fp8. Discovery imports
no host/provider. Existing HCU_DISABLE_OPS=vllm_aiter_fp8_moe is the kill switch;
no new user environment variable is required. Disabling the provider leaves
Core's explicit AITER request free to fail rather than silently changing backend.
Compile factors include source policy identity and AITER package version, while
ownership checks reject foreign model entries and changed registrations.

The staged Plugin wheel supplies discovery metadata in the temporary three-repo
overlay. Python still loads the actual three source trees, and system installs
are preserved. Staged wheel/native release acceptance is a separate gate.

## Next device checks

Inside gf_test_vllm_033_1130, after card 7 is idle:

```bash
cd /public/home/gaofang/gf_proj/vllm033-update/vllm033-GLM-5.3-Channel-FP8-w8a8
bash validate_glm53_native.sh
```

This standalone production-leaf diagnostic checks finite/nonzero outputs and
exact eager-vs-Graph replay with changed input/routing at small token counts.
It is not an independent numerical oracle. It refuses a busy card. After that,
full TP8 startup, actual weight loading, independent numerics, MTP/prefix/long
context, full HumanEval and matched 028/performance gates remain required.
Do not publish or claim the upgrade complete from the component results.
