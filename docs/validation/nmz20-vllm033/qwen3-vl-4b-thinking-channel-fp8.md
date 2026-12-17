# Qwen3-VL-4B-Thinking-Channel-FP8 on nmz30

Accepted under the no-thinking quality protocol on BW1100 card 5, PCI 0000:bf:00.0, gfx938 and TP1. The frozen Cookbook revision 33b85621bbf70854e5d27b6965b3bf648d41f67c selects HND, FLASH_ATTN, prefix caching, 16,384 batched tokens and 64 sequences. The checkpoint contains 252 E4M3 text weights with BF16 channel scales and 315 BF16 vision tensors. The run used Core 50bb10af668fed8d2aa2ce05b1f3288ec7965005, Adapter 6815fcdc11505675dc94263438df58a2eb07df8c and the Plugin Channel FP8 IPC route from 77bc8824f9bcc709e3be82be02ba72045586d67a. The Plugin was installed from a local wheel in an isolated overlay to supply the required entry-point metadata.

Both engines mapped 897 tensors with zero_copy and fallback=false. The rank 0 daemon PID 31583 started at 16:49:13 local time and logged 36 aliases. Birth identities and socket inodes were stable across engine restart. FULL and PIECEWISE graphs executed. Prefix cache deltas were 0, 1280, 1280 and 0. Separate red and blue image and MP4 requests returned the expected colors. The earlier Thinking run exercised separate reasoning and final content and is retained under its original settings.

HumanEval/0–15 passed 14/16 with both extraction methods. Canonical scored 16/16. All 16 model requests finished with stop and generated zero reasoning text. HumanEval/1 and /10 failed their assertions. The original template unconditionally opens the thinking block. The run-local template pre-closes an empty block when enable_thinking=false. The request cap was 16,384 tokens with eight concurrent greedy streaming requests.

Both engines exited 0. The producer exited 241 after SIGTERM. The owned socket and lock were removed. Card 5 returned to 5 MiB with no KFD PID on the card, and the container returned to its sleep process.

Primary evidence: task_dir/nmz30-vllm033-2gpu/qwen3-vl-4b-no-thinking.HMDIMW. Earlier Thinking evidence: task_dir/nmz20-vllm033-2gpu/qwen3-vl-4b-thinking-channel-fp8.mRfeWY and task_dir/nmz30-vllm033-2gpu/qwen3-vl-4b-thinking-channel-fp8-migration.w3MNjC.
