# Qwen3-VL-4B-Instruct BW1100 TP1, vLLM 0.33

On nmz30 physical GPU 5 (gfx938, PCI 0000:bf:00.0), Qwen/Qwen3-VL-4B-Instruct BF16 passed the serial HumanEval/0–15 research gate with 16/16 against 14/16; isolated canonical control passed 16/16. This bounded sample does not establish general accuracy.

- Cookbook `33b85621bbf70854e5d27b6965b3bf648d41f67c`, `qwen3-vl-4b-instruct-ifb-bw1100-1x-vllm-0281`: TP1 BF16, producer prefetch, default KV dtype for producer and consumer, HND requested, FLASH_ATTN, prefix caching, 16384 batched tokens and 64 sequences. Runtime selected LBHNC. FULL and PIECEWISE Graph captured and ran.
- Container-readable `/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-VL-4B-Instruct`: two shards, 8,875,719,344 bytes; 713 indexed tensors validated against shard headers. Original template, index, recipe, metadata and weight hashes retained.
- Core `50bb10af668fed8d2aa2ce05b1f3288ec7965005`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c`, Plugin `b20f77ef0ecef0fcd3438626b3c1e4cde1b0e12e`, with four unrelated pre-existing Skill edits. Core overlay, runtime package, launch profile and actual process environment/native mappings were recorded and checked.
- Strict `ipc_cache`, `mode=zero_copy`, `fallback=false`: producer sent 753 tensors plus 36 aliases; both consumers mapped 753 and served real requests. Producer PID, start identity and socket snapshots matched across engine-only restart. Arithmetic responses were correct.
- Prefix owner/repeat/sibling/cold API cached tokens were 0/1280/1280/0, matching Prometheus deltas. Red and blue images and videos returned their correct colors.
- HumanEval used frozen greedy requests, eight workers, real SSE, 16384 output tokens, original template and `enable_thinking=false`; all 16 finished with `stop` and no generated reasoning. Network-isolated scoring retained requests, responses and per-task outcomes; both original and generic extraction scored 16/16.
- At 2026-12-09 00:30:08 +0800, physical 4 and 5 were each 4 MiB with no associated KFD PID. Owned engines and producer exited and socket was removed. Existing zlib unbundle and HIP discovery warnings remain in logs.

Evidence and exact commands are under `task_dir/nmz30-vllm033-2gpu/qwen3-vl-4b-instruct.DfHUSa`. The adjacent SHA-256 manifest binds retained files. Fresh device and ownership checks are required for any new run.
