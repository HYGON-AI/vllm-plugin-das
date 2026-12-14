# Qwen3-VL-8B-Instruct-Channel-FP8 on nmz30

Accepted on physical card 5, BW1100 gfx938 at PCI 0000:bf:00.0, with TP1 in xiesl_vllm033_nmz30_public4. Cookbook revision 33b85621bbf70854e5d27b6965b3bf648d41f67c selects HND, FLASH_ATTN, FP8 E4M3 KV, prefix caching, 16,384 batched tokens and 64 sequences. vLLM 0.33 logs the HND layout as LBHNC. The 10,591,408,432-byte checkpoint has 252 E4M3 language weights with BF16 channel scales and 351 BF16 vision tensors.

The run used Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and Plugin 24716f9ed4f3dfe6835fed53c71d27c241e1b5a2. Core overlay checksums and the isolated Plugin wheel's FP8 provider, activation module and entry point were verified. The language path selected TritonFP8ScaledMMLinearKernel. No runtime source change was required.

Each engine mapped 934 tensors in zero_copy mode with fallback=false and served a real request. The rank 0 daemon PID 43718 advertised 35 aliases. Its birth and listening socket identities matched across both engine starts and stops. FULL and PIECEWISE Graph modes executed. Prefix deltas for owner, repeat, sibling and cold control were 0/1280/1280/0. Separate red and blue PNG and MP4 requests returned the expected colors.

The stock Instruct template and explicit enable_thinking=false produced zero reasoning text or thinking markers. HumanEval/0–15 scored 15/16 by both extraction methods against a 14/16 gate. HumanEval/1 failed its assertion. The isolated canonical control scored 16/16. All 16 greedy streaming requests finished with stop.

Both engines exited 0. The producer exited 241 after SIGTERM. Its socket, lock and directory were removed. Physical card 5 returned to 4 MiB with no card-associated KFD PID, and the container returned to its sleep process. The engine logs preserve nanobind shutdown diagnostics.

The first attempt supplied FP8 E4M3 KV only to serve. Strict IPC refused the mismatched kv_cache_dtype key and cleaned up. The accepted launch applied the same KV option to preload and serve and used a fresh socket directory.

Accepted evidence lives in task_dir/nmz30-vllm033-2gpu/qwen3-vl-8b-instruct-channel-fp8.awPZgj. The initial cache-key failure lives in task_dir/nmz30-vllm033-2gpu/qwen3-vl-8b-instruct-channel-fp8.btYyqI.
