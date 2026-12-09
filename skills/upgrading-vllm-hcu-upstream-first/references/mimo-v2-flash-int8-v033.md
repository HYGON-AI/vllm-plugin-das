# MiMo-V2-Flash Channel INT8 / vLLM 0.33

Core3e7a4fe40e owns model/MTP, DiffKV attention and CT loading. Adapter841325a is reused without production changes. Plugin base94c9aa5 carries scoped BF16 E256/local32/H4096/I2048/top8 EP8 admission with allgather_reducescatter, plus the MOE_C expert-map guard from fixed028 Plugin52c7bf4: aiter_moe_config_supports_expert_map in vllm_hcu/model_executor/layers/fused_moe/aiter_moe_dispatch.py. MODE10308101 must fall back before native launch because its sorting does not support canonical EP mapping.

Rebuild full Core native extensions for gfx936 against installed DTK Torch2.13/HIP7.2. Stage independently; do not mix old/new individual binaries. Development validation selected rebuilt payload artifacts/core-native-rebuild-20261208_142526_399221/site/vllm through THREE_REPO_NATIVE_ROOT. A standalone vllm command does not select the local three-repo source overlay. This is not installed-wheel release qualification.

Launch (within the source-bound environment prepared by test.sh):
    VLLM_PLUGINS=hcu_adapter vllm serve /public/opendas/DL_DATA/llm-models/MiMo-V2-Flash-Channel-INT8-w8a8 --tensor-parallel-size 8 --enable-expert-parallel --all2all-backend allgather_reducescatter --trust-remote-code --dtype bfloat16 --safetensors-load-strategy prefetch --attention-backend TRITON_ATTN_DIFFKV --moe-backend aiter --kv-cache-dtype bfloat16 --enable-prefix-caching --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 --tool-call-parser mimo --reasoning-parser qwen3 --enable-auto-tool-choice --max-num-batched-tokens 16384 --max-num-seqs 64 --served-model-name default_model --host 127.0.0.1 --port 8202

Validation on811 gfx936, 2026-12-08:
- Service startup completed; /v1/models returned200.
- HumanEval pass@1:156/164=95.12%, report rounded score0.9512; temperature0/top_p1/max_tokens16384/batch8/seed42, default chat template.
- Report: run/20261208_164556/20261208_172802/reports/default_model/humaneval.json in the model workspace; server log alongside.
- Native checks: alignment M1/16/256/16384, mapped/nonlocal routes; BF16 Silu numeric and changed-input Graph passed. Evidence tool/mimo-native-component.log.
- CPU MOE_C map guard regression:1passed.
- Runtime logs show unsupported-layout MOE_C fallback to official Core Triton. Do not claim native ASM/MOE_C acceleration, performance gains, all028 features migrated, independently qualified prefix hits or full-model changed-input Graph.

Accuracy:
    evalscope eval --model default_model --api-url http://127.0.0.1:8202/v1 --api-key EMPTY --eval-type openai_api --datasets humaneval --limit 164 --generation-config '{"temperature":0,"top_p":1,"max_tokens":16384}' --eval-batch-size 8 --timeout 6000 --seed 42 --work-dir /path/to/results

AI assistance was used. Human review is required before PR submission.
