# Qwen2-0.5B-Instruct on nmz30

Accepted by explicit user exception for this checkpoint on 2026-12-08. HumanEval/0–15 with thinking disabled scored 7/16 on strict IPC, 9/16 on the safetensors disk control and 16/16 on the isolated canonical control. The 14/16 quality threshold remains in effect for subsequent models. Both service runs retained the same request bytes. The disk control additionally passed HumanEval/0 and /2. Six of sixteen completions matched including finish reason. Request scheduling was independent, so the score difference remains unattributed.

On physical card 5, gfx938 at PCI 0000:bf:00.0, the frozen Cookbook recipe at 33b85621bbf70854e5d27b6965b3bf648d41f67c used TP1, BF16, FLASH_ATTN, HND resolving to LBHNC, prefix caching, 16384 batched tokens and 64 sequences. Both engines strictly mapped 267 tensors with zero-copy and fallback disabled, using the same rank-0 daemon PID 82127 and listening socket. The daemon advertised 24 aliases. Both engines captured FULL and PIECEWISE. Prefix probes measured 0/1344/1280/0 cached tokens in response usage and Prometheus. The first attempt's incorrect arithmetic reply is retained. The retry used the same prompt across engine restarts and verified identical replies while retaining the fixed quality protocol.

Both IPC engines and the disk control exited 0. The producer process group received SIGTERM and recorded status 241. Socket and companion lock were removed. The final physical GPU 5 check recorded 6 MiB and no KFD PID. Physical card 4 retained its existing workload.

Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and Plugin checkout 78777242fadaf2b193bb8ff4ff9eb6782940a676. The runtime overlay, installed Plugin wheel and package, native file hashes, container image ID and checkpoint digests are bound in the run evidence.

- First attempt: task_dir/nmz30-vllm033-2gpu/qwen2-05b-instruct.mgdE1Q
- Strict IPC acceptance: task_dir/nmz30-vllm033-2gpu/qwen2-05b-instruct-retry.c9QTFg
- Disk control: task_dir/nmz30-vllm033-2gpu/qwen2-05b-instruct-disk-reference.uGgqbK
