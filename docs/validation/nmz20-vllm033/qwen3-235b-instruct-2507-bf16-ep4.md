# Qwen3-235B-A22B-Instruct-2507 on BW1100 TP4 and EP4

The pinned Cookbook revision `33b85621bbf70854e5d27b6965b3bf648d41f67c`
uses BF16 weights, AITER expert parallelism, FLASH_ATTN, E4M3 KV, prefix
caching, a 32768-token context and Hermes tool parsing. Strict IPC and both
engines used the same recipe on physical cards 2, 3, 6 and 7. The retained
manifest covers all 118 weight shards and checkpoint metadata.

Core commit `feacfee7688bbc877beca4210006a859b45272c5` and Adapter
commit `7f8ae91a4b5990d2525fbbfc8b3714d82bc168b7` match the verified
candidate source files. The Core provider seam supplies the expert mask and
reads IPC support for the specific MoE configuration. The Adapter admits
the verified gfx938 BF16 EP4 geometry of 128 global and 32 local experts,
hidden dimension 4096, intermediate dimension 1536 and top-8 routing.
All 98 CPU contracts passed. The device probe compared each expert partition
on two inputs, producing a relative L2 error of 0.00387–0.00426 and matching
changed-input Graph replays. The model used the existing Plugin runtime.

The two engines mapped 1414 tensors per rank with disk fallback disabled.
The producer reported 187 aliases per rank. Producer process and socket
identities matched across the engine restart. Both engines answered a real
arithmetic request. FULL and PIECEWISE Graph appeared in request metrics.
The API and Prometheus prefix counts agreed at 0, 3264 and 0 for the owner,
repeat and salted cold requests. The default request returned 42, and Hermes
emitted the requested tool call.

The fixed no-thinking HumanEval/0–15 cohort passed 16/16 against the
10/16 model gate. All 16 SSE responses finished with `stop` and contained no
generated reasoning. The independent isolated canonical control passed 16/16.

Both engines exited 0. The producer exited 241 after deliberate termination.
The first cleanup memory snapshot still showed allocated memory and the
supervisor exited 1. A fresh snapshot after process exit showed all four
allocated cards at 3 MiB with no associated KFD PID. The owned socket
directory was then removed after checking for live UNIX sockets.

Run evidence is in
`task_dir/nmz30-vllm033-4gpu/qwen3-235b-bf16-ep.retry3`. Component
tests and earlier resource interruptions are recorded in
`task_dir/nmz30-vllm033-4gpu/qwen3-235b-bf16-ep.preflight`.
