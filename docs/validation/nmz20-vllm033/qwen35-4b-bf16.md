# Qwen3.5-4B BF16 BW1100 TP1, vLLM 0.33

On nmz30 physical GPU 5 (gfx938, PCI 0000:bf:00.0), Qwen/Qwen3.5-4B passed HumanEval/0–15 16/16 (research gate 14/16), with isolated canonical control 16/16. This bounded sample does not establish general accuracy.

- Cookbook `33b85621bbf70854e5d27b6965b3bf648d41f67c`, `qwen35-4b-ifb-bw1100-1x-vllm-0281`: TP1 BF16, default KV dtype on producer and consumers, HND requested, FLASH_ATTN, MTP3, prefix match unit 64, Mamba align and shared prefix checkpoint, Qwen3 coder tool parser, Qwen3 reasoning parser, 16384 batched tokens and 64 sequences. Runtime chose LBHNC; FULL and PIECEWISE graphs captured and executed.
- Container checkpoint `/public/opendas/DL_DATA/llm-models/qwen3.5/Qwen3.5-4B`: 2 shards, 9,319,828,096 bytes, 738 indexed tensors checked against every shard header. Recipe, stock template, index, metadata and weight SHA-256 are retained.
- Core `50bb10af668fed8d2aa2ce05b1f3288ec7965005`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c`, Plugin `170933b1608d57498048d866ad50c981d31d4287`. Core overlay and runtime package hashes passed before and after; actual module paths and native mappings were recorded. Four unrelated Plugin Skill edits were preserved.
- Strict IPC zero-copy with disk fallback disabled: target daemon sent 663 tensors plus 8 aliases, draft sent 18 plus 1; each consumer mapped both sets and served requests. Producer process and socket snapshots matched through engine-only restart. MTP metrics recorded 183 draft and 138 accepted tokens.
- Physical cache page 576 tokens: branch owner/junction/sibling/cold API hits 0/4,672/4,672/0, matching Prometheus deltas; 4,672 is not page aligned. Tool call, red/blue image and red/blue video passed. A separate default-thinking request returned reasoning and final 42.
- HumanEval used frozen greedy requests, eight workers, real SSE, 16,384 output tokens, stock template with `enable_thinking=false`. All 16 finished `stop` without reasoning. Original and normalized extraction each scored 16/16 in isolated scoring. Raw requests, SSE, finish reasons and scores are retained.
- Both engines and supervisor exited 0; the intentionally stopped producer exited 241. Owned sockets were removed. After cleanup physical 4 and 5 each used 3 MiB with no associated KFD PID. Logs retain zlib unbundle and HIP discovery warnings.

Evidence and exact commands: `task_dir/nmz30-vllm033-2gpu/qwen35-4b.8JWFeNov`. The adjacent SHA-256 manifest binds the retained evidence. Fresh device and ownership checks are required for any new run.
