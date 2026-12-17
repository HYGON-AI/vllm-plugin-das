# Qwen2.5-14B-Instruct on nmz30

Accepted on physical card 5 (gfx938, PCI 0000:bf:00.0) at TP1. The pinned BW1100 IFB Cookbook recipe at 33b85621bbf70854e5d27b6965b3bf648d41f67c used BF16 weights and KV cache, FLASH_ATTN, prefix caching, 16384 batched tokens and 64 sequences. Both vLLM 0.33 engines used the V2 model runner and resolved HND to LBHNC. The eight BF16 shards contain 579 indexed tensors; shard headers, index, original template and before/after weight hashes were checked. The checkpoint has an untied output head.

Both engines mapped 532 tensors with zero-copy IPC and fallback disabled. The same target daemon (container PID 155831) advertised 47 aliases; the producer's PID, start identity and socket identities matched across the engine-only restart. Before launches, the host KFD PIDs were checked against the producer process group using Docker's host PIDs and /proc NSpid. Both engines captured FULL and PIECEWISE Graphs and returned 42 to the identical prompt; the changed arithmetic request returned 4. API and Prometheus agreed on prefix hits of 0/1344/1344/0 tokens. The logs record hipBLASLt errors followed by the runtime's unfused fallback; this is the observed execution path, not a performance qualification.

The frozen HumanEval/0–15 cohort used the original template, thinking disabled and real SSE. All 16 requests finished with stop and no generated reasoning. Raw and normalized extraction each scored 15/16 against the 14/16 gate; HumanEval/10 failed with AssertionError. The isolated canonical control passed 16/16.

Both engines exited 0. The producer exited 241 after SIGTERM. Its socket and lock were removed; card 5 returned to 5 MiB with no KFD PID. The run retains launch arguments, process checks, mapped runtime libraries, raw requests/responses, metric snapshots and isolated scores.

Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and Plugin checkout 82597882dfe97f99b4ae8238c28afa2912b227b5. The evidence manifest binds the installed runtime and Core overlay used for this run.

Evidence directory `task_dir/nmz30-vllm033-2gpu/qwen25-14b-instruct.OmDQoP`.
