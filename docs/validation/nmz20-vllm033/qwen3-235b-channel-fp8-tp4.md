# Qwen3-235B-A22B Channel FP8 on BW1100 TP4

The pinned Cookbook revision 33b85621bbf70854e5d27b6965b3bf648d41f67c
uses TP4, AITER, FLASH_ATTN, E4M3 KV, prefix caching, 16384 batched tokens
and 64 sequences. The checkpoint declares compressed-tensors static channel
FP8 weights and dynamic token FP8 activation. Its 118 shard headers matched
73,417 index entries. Full shard SHA256 records are retained with the run.

The Plugin adds the explicit Qwen3 MoE channel-FP8 route for E128, H4096,
intermediate 1536, top-8, TP4 and local intermediate 384. It binds canonical
weights to the existing AITER channel interface and rejects incompatible
topology. Native component checks on gfx938 gave relative L2 errors 0.0466
and 0.0445 against the independent reference. Both changed-input graph
replays agreed with their respective eager results.

The producer loaded 118/118 shards and served four ranks. Both engines used
strict zero-copy IPC with fallback disabled. Each rank mapped 1602 tensors
and the producer reported 187 aliases per rank. Producer process and socket
identities matched across the engine-only restart. Both engines answered a
real arithmetic request. FULL and PIECEWISE graph execution appeared in the
restart log.

No-thinking HumanEval/0–15 passed 16/16 against the 14/16 research gate.
All responses were real SSE, with stop finish reasons and no generated
reasoning. The independently isolated canonical control passed 16/16.
Default thinking and explicit thinking produced reasoning and final content.
The tool call returned the requested function. API and Prometheus prefix
counts agreed at 0, 3264 and 0 for owner, repeat and salted cold requests.

The engine's Python path used the recorded Core overlay and isolated Plugin
site. Loaded Core native shared libraries came from the installed package
path. Their checksums matched the recorded overlay files. The supervisor
exited 0 after releasing the owned processes. The producer's 241 exit is
the deliberate group termination. Physical cards 0–3 were 3 MiB each and
had no associated KFD PID in the cleanup snapshot.

Evidence: task_dir/nmz30-vllm033-4gpu/qwen3-235b-channel-fp8.retry1
Component and checkpoint preflight: task_dir/nmz30-vllm033-4gpu/qwen3-235b-channel-fp8.preflight
The earlier path error and interrupted resource checks remain in preflight.
