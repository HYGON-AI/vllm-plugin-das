# Qwen3-VL-8B-Instruct BW1100 TP1, vLLM 0.33

On nmz30 physical GPU 5 (gfx938, PCI 0000:bf:00.0), Qwen/Qwen3-VL-8B-Instruct BF16 passed the serial HumanEval/0–15 research gate with 15/16 against 14/16; isolated canonical control passed 16/16. HumanEval/1 failed an assertion. This bounded sample does not establish general accuracy.

- Cookbook `33b85621bbf70854e5d27b6965b3bf648d41f67c`, `qwen3-vl-8b-instruct-ifb-bw1100-1x-vllm-0281`: TP1 BF16, producer prefetch, E4M3 KV for producer and consumers, HND requested, FLASH_ATTN, prefix caching, 16384 batched tokens and 64 sequences. Runtime selected LBHNC. FULL and PIECEWISE Graph captured and ran.
- Container-readable `/public/opendas/DL_DATA/llm-models/qwen3/Qwen3-VL-8B-Instruct`: four shards, 17,534,339,512 bytes, 750 BF16 tensors checked against all index entries. Original template, index, recipe, metadata and weight hashes retained.
- Core `50bb10af668fed8d2aa2ce05b1f3288ec7965005`, Adapter `6815fcdc11505675dc94263438df58a2eb07df8c`, Plugin `acb7568191b7a81eb5ce0d8cc140f4c830153478`, with four unrelated pre-existing Skill edits. Core overlay, runtime package, launch profile and actual process environment and native mappings were recorded. The two mapped Core native libraries resolve via overlay symlinks to installed libraries with matching hashes; other actual native libraries were hashed after the run.
- Strict `ipc_cache`, `mode=zero_copy`, `fallback=false`: producer sent 790 tensors plus 35 aliases; both consumers mapped 790 and served real requests. Producer PID, start identity and socket snapshots matched across engine-only restart. Arithmetic responses were correct.
- Prefix owner/repeat/sibling/cold API cached tokens were 0/1280/1280/0, matching Prometheus deltas. Red and blue images and videos returned their correct colors.
- HumanEval used frozen greedy requests, eight workers, real SSE, 16384 output tokens, original Instruct template and `enable_thinking=false`; all 16 finished with `stop` and no generated reasoning. Network-isolated scoring retained requests, responses and per-task outcomes; both original and generic extraction scored 15/16.
- After cleanup, physical 4 and 5 were each 4 MiB with no associated KFD PID. Owned engines and producer exited and socket was removed. Existing zlib unbundle and HIP discovery warnings remain in logs.

Evidence and exact commands are under `task_dir/nmz30-vllm033-2gpu/qwen3-vl-8b-instruct.uhWPIoHs`. The adjacent SHA-256 manifest binds retained files. Fresh device and ownership checks are required for any new run.
