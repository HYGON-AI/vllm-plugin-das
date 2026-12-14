# Qwen3-VL-32B-Instruct BW1100 TP1, vLLM 0.33

On nmz30 physical GPU 5 (gfx938, PCI 0000:bf:00.0), Qwen/Qwen3-VL-32B-Instruct BF16 passed the serial HumanEval/0–15 research gate with 15/16 against 14/16; isolated canonical control passed 16/16. HumanEval/10 failed an assertion under both original and generic extraction. This bounded sample does not establish general accuracy.

- Cookbook revision `33b85621bbf70854e5d27b6965b3bf648d41f67c`, `qwen3-vl-32b-instruct-ifb-bw1100-1x-vllm-0281`: TP1 BF16, producer prefetch, E4M3 KV on producer and engine, HND requested, FLASH_ATTN, prefix caching, 16384 batched tokens and 64 sequences. Runtime selected LBHNC. Both FULL and PIECEWISE Graph captured and ran.
- Container-readable `/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-VL-32B-Instruct`: 14 shards, 66,714,912,872 bytes, 1,058 indexed tensors validated against shard headers. Original template, index, recipe, metadata and weight hashes retained.
- Core `50bb10af668fed8d2aa2ce05b1f3288ec7965005`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c`, Plugin `f05228d81f813818521a9834e1f5360313da6dd0`, with four unrelated pre-existing Skill edits. Core overlay, runtime package, launch profile and process environment/native mappings were recorded and checked.
- Strict `ipc_cache`, `mode=zero_copy`, `fallback=false`: producer sent 1,126 tensors plus 63 aliases; both consumers mapped 1,126 and served real requests. Producer PID, start identity and socket snapshots matched across engine-only restart. Both answered 42 with `stop`.
- Prefix owner/repeat/sibling/cold API cached tokens were 0/1280/1280/0, matching Prometheus deltas. Red and blue images and videos returned their correct colors.
- HumanEval used frozen greedy requests, eight workers, real SSE, 16384 output tokens, original template and `enable_thinking=false`; all 16 finished with `stop` and no generated reasoning. Network-isolated scoring retained all requests, responses and per-task outcomes.
- At 2026-12-09 00:16:55 +0800, physical 4 and 5 were each 4 MiB with no associated KFD PID. Owned engines and producer exited and socket was removed. Existing zlib unbundle and HIP discovery warnings remain in logs.

Evidence and exact commands are under `task_dir/nmz30-vllm033-2gpu/qwen3-vl-32b-instruct.zp_ray4a`. The adjacent SHA-256 manifest binds retained files. Fresh device and ownership checks are required for any new run.
