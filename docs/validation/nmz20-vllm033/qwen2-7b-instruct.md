# Qwen2-7B-Instruct on nmz30

Accepted on physical card 5 (gfx938, PCI 0000:bf:00.0) at TP1. The pinned BW1100 IFB Cookbook recipe at 33b85621bbf70854e5d27b6965b3bf648d41f67c used BF16 weights and KV cache, FLASH_ATTN, HND layout, prefix caching, 16384 batched tokens and 64 sequences. Both vLLM 0.33 engines used the V2 model runner and resolved HND to LBHNC. The original four BF16 shards contain 339 indexed tensors. Shard, index, config and original template checks passed.

Both engines mapped 312 tensors with zero-copy IPC and fallback disabled. The same target daemon (container PID 108392) advertised 27 aliases. Its PID, start identity, group and listening socket matched across engine-only restart. Host PGID 1369993 was matched to the preload leader via NSpid before both launches. Both engines captured FULL and PIECEWISE Graphs and returned 42 to the identical prompt. The changed arithmetic request returned 4. API and Prometheus agreed on prefix hit deltas of 0/1344/1280/0 tokens.

The frozen HumanEval/0–15 cohort used the original template, thinking disabled and real SSE. All 16 requests finished with stop and no reasoning. Raw and normalized extraction both scored 15/16 against the 14/16 gate. HumanEval/2 failed with AssertionError. The isolated canonical control passed 16/16.

Both engines exited 0. The producer exited 241 after SIGTERM. Its socket and lock were removed, and card 5 returned to 5 MiB with no KFD PID. The run contains the exact launch arguments, device and process checks, native mappings, raw requests/responses and isolated score results.

Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and Plugin checkout 27f019a3aebb2f07a20d7890e1103817b412af59. The evidence manifest binds the installed runtime and Core overlay used for the run.

Evidence directory `task_dir/nmz30-vllm033-2gpu/qwen2-7b-instruct.uTst7S`.
