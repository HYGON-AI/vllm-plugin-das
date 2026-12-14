# Qwen3.8-27B BF16 BW1100 TP1, vLLM 0.33

On nmz30 physical GPU 5 (gfx938, PCI 0000:bf:00.0), Qwen/Qwen3.8-27B passed the HumanEval/0–15 research gate of 14/16 with 16/16 raw and normalized, and the separate isolated canonical control passed 16/16. This bounded sample does not establish general accuracy.

- Cookbook `33b85621bbf70854e5d27b6965b3bf648d41f67c`, `qwen38-27b-ifb-bw1100-1x-vllm-0281`: TP1 BF16, E4M3 KV on producer and consumers, HND requested, FLASH_ATTN, MTP3, prefix unit 64, Mamba align and shared prefix checkpoint, Qwen3 coder tool and Qwen3 reasoning parsers, 16384 batched tokens and 64 sequences. Runtime selected LBHNC; FULL and PIECEWISE graphs captured and executed.
- Container checkpoint `/public/opendas/DL_DATA/llm-models/qwen3.8/Qwen3.8-27B`: 18 shards, 55,563,006,776 bytes, 1,199 indexed tensors checked against shard headers. Architecture `Qwen3_5ForConditionalGeneration`; stock template, index, metadata, recipe and weight hashes retained.
- Core `50bb10af668fed8d2aa2ce05b1f3288ec7965005`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c`, Plugin `87cbeabc2e3ac3e830d79738403e485eb6f242dc`. Core overlay and runtime hashes checked before and after, actual Python paths recorded. Four unrelated Plugin Skill edits remained untouched.
- Strict zero-copy IPC with disk fallback disabled: target daemon sent 1,060 tensors plus 15 aliases, draft sent 19 plus zero; each consumer mapped both sets and served real requests. Producer process and socket snapshots matched through engine-only restart. MTP metrics recorded 57 draft and 50 accepted tokens.
- Physical cache page 1,600 tokens: branch owner/junction/sibling/cold API hits 0/4,672/4,672/0, matching Prometheus deltas; 4,672 is not page aligned. Tool call, red/blue image and red/blue video passed. A separate default-thinking request returned reasoning and final 42.
- HumanEval used frozen greedy requests, eight workers, real SSE, 16,384 output tokens, stock template and `enable_thinking=false`; all 16 finished `stop` without reasoning. Raw requests, SSE, finish reasons and both isolated score sets are retained.
- Both engines and supervisor exited 0; the intentionally stopped producer exited 241. Owned sockets were removed. At final check 2026-12-09 03:35:16 +08 physical 4 and 5 each used 3 MiB and had no associated KFD PID. Logs retain zlib unbundle and HIP discovery warnings.

Evidence and commands: `task_dir/nmz30-vllm033-2gpu/qwen38-27b-bf16.vg0fnsuc`. The adjacent SHA-256 manifest binds retained evidence. Fresh device and ownership checks are required for any new run.
