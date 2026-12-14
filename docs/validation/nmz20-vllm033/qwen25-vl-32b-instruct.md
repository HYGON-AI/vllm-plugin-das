# Qwen2.5-VL-32B-Instruct on nmz30

Accepted on physical card 5 (gfx938, PCI 0000:bf:00.0), TP1, with the BW1100 IFB recipe at Cookbook 33b85621bbf70854e5d27b6965b3bf648d41f67c. BF16 checkpoint, E4M3 KV, FLASH_ATTN, prefix caching, chunked prefill, maximum context 32768, 16384 batched tokens and 64 sequences were retained. Core resolves HND to LBHNC. The 18 checkpoint shard headers match the index (1161 tensors: 771 BF16, 390 FP32); the original template, metadata and full shard hashes were frozen and checked after the run.

Both engines mapped 1037 tensors in strict zero-copy IPC with fallback disabled; the daemon sent 63 aliases. PID/start and listening socket snapshots matched through engine-only restart. Both engines captured FULL and PIECEWISE graphs, served real requests and exited 0. API and Prometheus prefix hits agreed at 0/1344/1280/0 tokens. Red and blue images were identified correctly, with stop finish reasons. A 32744-token prompt returned 42 with stop; raw request and response are retained. The logs include unbundle zlib and HIP runtime discovery warnings; these did not prevent this measured path from running and are retained for investigation.

HumanEval/0–15 used the original template, explicit thinking disabled, real SSE and isolated scoring. All 16 responses finished with stop and no generated reasoning. Both raw and normalized scores were 16/16 against the 14/16 gate; isolated canonical control was 16/16.

The first attempt stopped before the first engine because the inherited 60000 MiB supervisor guard was smaller than the producer's 62.44 GiB weight allocation. It was cleaned up and preserved in `task_dir/nmz30-vllm033-2gpu/qwen25-vl-32b-instruct.BiuKAR`. The fresh retry raised only that guard to 100000 MiB and retained per-launch host NSpid/docker top/PGID and continuous KFD competition checks. No external competition was recorded. Both cards 4 and 5 were 5 MiB with no associated KFD PID after cleanup; the producer exited 241 on SIGTERM and its socket and lock were removed.

Runtime Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c, Plugin checkout 9f382f2a337e8483683894c230d174d26323ac76. The manifest binds installed runtime, Core overlay, commands, raw results and device observations. This is functional and quality qualification, not a performance benchmark.

Evidence directory `task_dir/nmz30-vllm033-2gpu/qwen25-vl-32b-instruct-retry.crTLft`.
