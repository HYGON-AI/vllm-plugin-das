# Qwen3-4B-Thinking-2507-Channel-FP8 on nmz20

Accepted on BW1100 card 3 at PCI 0000:05:00.0 (gfx938), TP1 IFB. This run used the checkpoint at /public/opendas/DL_DATA/llm-models/qwen3/Qwen3-4B-Thinking-2507-Channel-FP8. Its one shard has 252 E4M3 weights and 252 BF16 channel scales across 36 layers, with dynamic token FP8 activations. Core CT loads the scales into FP32 parameters. Adapter discovers the Plugin's explicit qwen3-channel-fp8-ipc capability, and the Plugin restores processed layouts and KV scale state through Core's TritonFP8ScaledMMLinearKernel path.

The profile retained TP1, FLASH_ATTN, HND (LBHNC in v0.33), automatic KV dtype, prefix caching, Hermes auto tool choice, Qwen3 reasoning and default thinking. The engine resolved a context limit of 262,144, used 16,384 batched tokens and allowed 64 sequences. Both engines captured FULL and PIECEWISE Graphs. Restart logs recorded 19,440 FULL and 9 PIECEWISE executions. [Frozen Cookbook recipe](https://github.com/HYGON-AI/inference-cookbook-das/blob/33b85621bbf70854e5d27b6965b3bf648d41f67c/docs/model-deployment/vllm/qwen3.md#L1007-L1023)

Both engines used ipc_cache, zero_copy and fallback=false, and each mapped 579 tensors. The target daemon reported 36 aliases. The EngineCore PID changed from 532152 to 538370. The target daemon PID 530621 started at 15:17:28 on 2026-12-08 (UTC+08:00), with start tick 71222115. Its parent PID 530181, birth identity, filesystem socket inode 201866737 and listening socket inode 820152551 matched through both engine startups and shutdowns. Both real requests returned 42 and separate reasoning.

Prefix owner, repeat, sibling and cold cached-token counts were 0, 1,280, 1,280 and 0, matching Prometheus counter deltas. Hermes emitted get_weather for Shanghai with finish reason tool_calls. Qwen3 returned separate reasoning and the completed answer on the short reasoning probe.

HumanEval/0–15 pass@1 was **15/16**, with a 14/16 gate. Isolated canonical scoring passed 16/16. Generation used temperature zero, eight concurrent requests, default thinking and a 16,384-token output budget. Fifteen responses ended with stop. HumanEval/2 reached length while still reasoning and provided no final code. Standard extraction and the replay with generic fence normalization produced the same score.

Both engines exited 0. The producer exited 241 after SIGTERM. The closed socket, its companion lock and its task directory were removed. Card 3 returned to 2 MiB, no KFD PID remained and the container returned to its sleep process. The engine shutdown emitted nanobind reference-count warnings. Earlier preflights preserve the initial on-disk scale assertion, hidden-device extension-discovery failure and abbreviated CLI help check. The hardware run used the corrected preflight.

Core 48fe50c9abad444a504bd22c8e361cee44e247f8 ran through the recorded Python overlay over wheel 6d95a597b8. Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and Plugin 5c1083e2e118c16aec7be71aba2058797ec99dbe ran editable. This validation reused the existing implementation.

Evidence is under task_dir/nmz20-vllm033-2gpu/qwen3-4b-thinking-2507-channel-fp8.CNA7Mh. The manifest binds the exact launcher, checkpoint header and shard digest, daemon and engine snapshots, source and distribution identities, raw requests and responses, isolated scoring and device release.
