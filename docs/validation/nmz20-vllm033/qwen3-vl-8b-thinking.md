# Qwen3-VL-8B-Thinking BW1100 TP1, vLLM 0.33

On nmz30 physical GPU 5 (gfx938, PCI 0000:bf:00.0), Qwen/Qwen3-VL-8B-Thinking BF16 passed the serial no-thinking HumanEval/0–15 research gate with 14/16 (threshold 14); isolated canonical control passed 16/16. HumanEval/1 and /10 failed assertions. This bounded sample does not establish general accuracy.

- Cookbook `33b85621bbf70854e5d27b6965b3bf648d41f67c`, `qwen3-vl-8b-thinking-ifb-bw1100-1x-vllm-0281`: TP1 BF16, producer prefetch, E4M3 KV for producer and consumers, HND requested, FLASH_ATTN, prefix caching, Qwen3 reasoning parser, 16384 batched tokens and 64 sequences. Runtime selected LBHNC. FULL and PIECEWISE Graph captured and ran.
- Container-readable `/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-VL-8B-Thinking`: four shards, 17,534,339,512 bytes, 750 indexed tensors checked against all shard headers. Original template, index, recipe, metadata and weight hashes retained.
- Core `50bb10af668fed8d2aa2ce05b1f3288ec7965005`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c`, Plugin `1470fa663cc9c86b74094421c69fe78b0ca5249f`, with four unrelated pre-existing Skill edits preserved. Core overlay and runtime package checksums passed before and after; actual process environments and native mappings were captured.
- Strict `ipc_cache`, `mode=zero_copy`, `fallback=false`: producer sent 790 tensors plus 35 aliases; both consumers mapped 790 and served real requests. Producer PID, start identity and socket snapshots matched across engine-only restart.
- Prefix owner/repeat/sibling/cold API cached tokens were 0/1280/1280/0, matching Prometheus deltas. Red and blue images and videos returned correct colors. Default thinking separately produced reasoning and final answer 42 with stop.
- HumanEval used frozen greedy requests, eight workers, real SSE, 16384 output tokens, `enable_thinking=false` and a run-local template with an empty closed thinking block. All 16 finished with `stop`, with no generated reasoning. Network-isolated scoring retained requests, responses and per-task outcomes; both original and generic extraction scored 14/16.
- After cleanup, physical 4 and 5 were each 4 MiB with no associated KFD PID. Owned engines and producer exited and the socket was removed. Existing zlib unbundle, HIP discovery and nanobind warnings remain in logs.

Evidence and exact commands are under `task_dir/nmz30-vllm033-2gpu/qwen3-vl-8b-thinking.zmXJNnFK`. The adjacent SHA-256 manifest binds retained files. Fresh device and ownership checks are required for any new run.
