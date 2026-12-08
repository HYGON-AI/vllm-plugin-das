# Hy3 Channel INT8 EP8 v0.33

Historical user-run service: run/20261208_111743, Application startup complete.
HumanEval: 152/164, 92.68%; raw report retained in humaneval.json.
Core3e7a4fe40e, Adaptera625e68f, Plugin44bfe6d plus working changes.
Runtime uses candidate gfx936 native binaries under artifacts/core-native-gfx936,
not arbitrary installed Core libraries. The submitted source is not a fresh wheel qualification.

## Implementation and limits

Core owns model, CT loading, routing and reduction. Plugin admits only Hy3 BF16
E192/local24/H4096/I1536/top8 EP8 on gfx936; existing EP2 remains separate.
The native AITER component recheck FAILED numerical comparison (77.1% mismatch);
retain that failure. The Hy3 execution guard forces whole-call Core Triton fallback
rather than executing the unqualified native plan. AITER selection is not ASM
qualification or a performance improvement. No new Adapter production change.
The historical parser CPU check passed; native/Graph and final-source model
revalidation remain separate. Do not interpret the model score as native-plan acceptance.

## Recorded launch recipe

    vllm serve /public/opendas/DL_DATA/llm-models/Hy3-Channel-INT8-w8a8 --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 --served-model-name default_model --trust-remote-code --enable-expert-parallel --dtype bfloat16 --attention-backend FLASH_ATTN --moe-backend aiter --kv-cache-dtype fp8_e5m2 --enable-prefix-caching --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 --enable-auto-tool-choice --tool-call-parser hy_v3 --reasoning-parser hy_v3 --max-num-batched-tokens 16384 --max-num-seqs 64

Effective model length in engine log:262144. See original run's test.sh for source overlay and native selection.
AI-assisted preparation; original full-model evaluation manually executed by user.
