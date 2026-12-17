# BGE reranker v2 M3 vLLM 0.33 on BW1100

Accepted on nmz30 GPU 3, BW1100 gfx938 (PCI `0000:86:00.0`). The [BW1100 Cookbook recipe](https://github.com/HYGON-AI/inference-cookbook-das/blob/33b85621bbf70854e5d27b6965b3bf648d41f67c/docs/model-deployment/vllm/bge-reranker.md#L19) uses TP1 with BF16, length 8192, 16384 batched tokens and 64 sequences. The v0.33 service kept these parameters and selected the pooling runner.

- The recipe's explicit `FLASH_ATTN` hit the current HCU Flash backend's encoder-only admission check. The working v0.33 profile explicitly selects `ROCM_ATTN`. Core's encoder call site runs noncausal variable-length direct Q/K/V attention through Triton `context_attention_fwd`. This qualifies the encoder function and recipe API with that provider.
- Both engines served `/v1/rerank` through strict zero-copy IPC, each mapping 394 tensors with disk fallback disabled. The process birth IDs and socket matched the same live daemon across the engine restart.
- The Cookbook query ranked the relevant document first. A reverse-input-order probe ranked that same document first at its new index. All four responses had finite scores and correct ranking. The relevant score was about 0.99886 and the irrelevant score about 0.0000172. These are Cookbook-level ranking checks.
- The pooling runner selected and captured PIECEWISE Graph. The engine logs record the default pooling mode selection. Both engine exits were zero. The producer stopped on SIGTERM with exit 241 and the target GPU allocation returned to idle. This encoder-only profile has no autoregressive KV-prefix or MTP path.
- Tested Core `48fe50c9abad444a504bd22c8e361cee44e247f8`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c` and Plugin `af8af99357ea323570c40e83fc602c3bfd9633c2` on image `sha256:6129f18f77c865a1237ee23cc2ce93b896184a469ce962d9333c52eb0a53a6e0`.

Raw commands, logs and responses are under `task_dir/nmz30-vllm033-2gpu/bge-reranker-v2-m3-rocm.ESThVh`. The initial backend rejection is under `bge-reranker-v2-m3` in the same task directory. The adjacent manifest binds the evidence.
