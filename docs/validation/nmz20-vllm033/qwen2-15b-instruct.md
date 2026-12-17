# Qwen2-1.5B-Instruct on nmz30

The user approved an exception for this checkpoint on 2026-12-08. With thinking disabled, HumanEval/0–15 scored 10/16 on strict IPC, 9/16 on the safetensors control and 16/16 on the isolated canonical control. The quality gate of 14/16 remains in effect for later models. The IPC and disk requests were byte-identical. Twelve completions matched, including finish reasons. HumanEval/10 passed only with IPC. The independently scheduled batches leave the difference unattributed.

The frozen BW1100 Cookbook recipe at 33b85621bbf70854e5d27b6965b3bf648d41f67c used TP1, BF16, FLASH_ATTN, HND resolving to LBHNC, prefix caching, 16384 batched tokens and 64 sequences. The run used physical card 5, gfx938 at PCI 0000:bf:00.0. Both engines mapped 311 tensors in zero-copy mode with fallback disabled. They shared daemon PID 94474 and the same listening socket across the engine-only restart. The daemon advertised 28 aliases. Both engines captured FULL and PIECEWISE Graphs. API and Prometheus showed 0/1344/1280/0 prefix hits in tokens. Both IPC engines returned the same incorrect arithmetic answer, 50, to the question asking which number follows 41.

Both engines and the disk control exited 0. The producer stopped with status 241 after SIGTERM. Its socket and companion lock were removed. Physical card 5 returned to 6 MiB with no KFD PID after both runs. The first preload attempt ended at the process ownership check because it compared a container process group ID against the host namespace. The retry resolved and verified the host process group before each engine launch.

Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and Plugin checkout f080a39a2b5d8e0040d3227c9f8e5285228257af. The manifest binds the checkpoint, original template, Cookbook, source, installed runtime, native mappings, raw SSE, isolated scores and cleanup evidence.

- First preload attempt — task_dir/nmz30-vllm033-2gpu/qwen2-15b-instruct.tbMFO1
- Strict IPC run — task_dir/nmz30-vllm033-2gpu/qwen2-15b-instruct-retry.lhVRhM
- Disk control — task_dir/nmz30-vllm033-2gpu/qwen2-15b-instruct-disk-reference.C1VVUQ
