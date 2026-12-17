# Qwen3-Next-80B-A3B-Instruct BF16 on BW1100 TP4

The pinned Cookbook revision 33b85621bbf70854e5d27b6965b3bf648d41f67c
uses TP4, FLASH_ATTN, E4M3 KV, the multiprocess executor and 16384 batched
tokens. Its disable-cascade-attention flag is accepted but has no effect on
vLLM 0.33. The model default context length is 262144. The 41 checkpoint
shards matched 75944 indexed BF16 tensors and have retained full SHA256
records. The model selected the Triton unquantized MoE backend.

Strict zero-copy IPC with disk fallback disabled mapped 736 tensors per rank
on each of two engines. The producer reported 251 aliases per rank and its
process and socket identities matched across the engine-only restart. Both
engines answered a real request. FULL and PIECEWISE graph execution appeared
in the service log.

No-thinking HumanEval/0–15 passed 16/16 with all real SSE responses ending
in stop and no generated reasoning. The isolated canonical control passed
16/16. The default request returned 42 with stop. Hybrid prefix caching
used a 576-token physical page. API and Prometheus hits agreed at 0, 2304,
and 0 for owner, repeat and salted cold requests. The prefix probes reached
their 16-token generation cap and retained text and finish reasons.

The Core overlay and isolated Plugin runtime checks passed. The tested Plugin
site was built from commit 475d9d76 plus no model-specific source changes.
The supervisor exited 0, and producer exit 241 records deliberate group
termination. The four physical cards showed 3 MiB each and no associated KFD
PID at cleanup.

Evidence: task_dir/nmz30-vllm033-4gpu/qwen3-next-80b.preflight
