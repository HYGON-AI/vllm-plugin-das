# Qwen3-VL-8B-Thinking-Channel-FP8 on nmz30

Accepted on physical card 5, BW1100 gfx938 at PCI 0000:bf:00.0, with TP1 in xiesl_vllm033_nmz30_public4. Frozen Cookbook revision 33b85621bbf70854e5d27b6965b3bf648d41f67c selects HND, FLASH_ATTN, FP8 E4M3 KV, prefix caching, the qwen3 reasoning parser, default thinking, 16,384 batched tokens and 64 sequences. vLLM 0.33 logs HND as LBHNC. The three checkpoint shards total 10,591,405,800 bytes. Their index and tensor headers agree, including 252 E4M3 language weights with BF16 channel scales and 351 BF16 vision tensors.

The run verified Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and the isolated Plugin FP8 source from 24716f9ed4f3dfe6835fed53c71d27c241e1b5a2 against Plugin checkout 2bbacf933de4195fb752e2543f119f7cd4bbab70. Runtime picked TritonFP8ScaledMMLinearKernel. Both preload and serve used fp8_e4m3 for consistent strict IPC identity.

Both engines served real requests and mapped 934 tensors in zero_copy mode with fallback=false. Daemon PID 58744 advertised 35 aliases and retained its process and socket identities through the engine-only restart. FULL and PIECEWISE Graph modes executed. Prefix hits for owner, repeat, sibling and cold control were 0/1280/1280/0. Red and blue PNG and MP4 requests returned the expected colors.

The run-local template preserves default thinking and closes an empty thinking block when a request sets enable_thinking=false. The default-thinking API probe returned a separate reasoning field and final answer. With thinking disabled, the 16 HumanEval SSE requests returned no reasoning characters or thinking markers. Finish reasons were 1 length, 15 stop. HumanEval/0–15 scored raw 14/16, normalized 14/16 against the 14/16 gate. Failed normalized tasks were HumanEval/1, HumanEval/10. The isolated canonical control scored 16/16.

Both engines exited 0. The producer exited 241 after SIGTERM. Its socket, lock and directory were removed. Card 5 returned to 6 MiB with no card-associated KFD PID. The runtime logs retain startup and shutdown diagnostics.

Evidence is stored at task_dir/nmz30-vllm033-2gpu/qwen3-vl-8b-thinking-channel-fp8.LTc8xl.
