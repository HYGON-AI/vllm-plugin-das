# Qwen3.5-122B-A10B Channel FP8 on nmz30

Qualified the BW1100 four-card profile on physical GPUs 3, 4, 6 and 7
(gfx938, 144 GiB per card). The immutable Cookbook commit is
`33b85621bbf70854e5d27b6965b3bf648d41f67c`. The runtime used TP4,
AITER raw Triton FP8 MoE, FLASH_ATTN, explicit E4M3 KV, MTP3 and 64-token
hybrid prefix matching with shared Mamba checkpoints. The Cookbook sets
HND, which resolves to the v0.33 LBHNC layout on this route. The recipe
retained 16,384 batched tokens, 64 sequences, the 262,144-token model context,
and the Qwen3 reasoning and Qwen3 Coder tool parsers.

## Checkpoint and runtime

- The candidate directory is
  `/public/opendas/DL_DATA/llm-models/qwen3.5/Qwen3.5-122B-A10B-Channel-FP8`.
  The publisher's ModelScope listing matched all 48 local files, including
  the SHA-256 of each of the 39 shards. The index matched all 3,120 tensor
  headers and 127,399,655,392 payload bytes. Its metadata reports the
  original 250,173,007,840-byte total. The checkpoint's embedded tokenizer
  template was used directly and produces a closed empty think block for
  disabled thinking.
- The target uses fused CT channel FP8 expert tensors. The MTP branch stores
  775 E4M3 weights, 775 FP32 scales and 10 BF16 tensors. Both target and draft
  have E256 / H3072 / rank-local I256 / top-8 routed experts. AITER selected
  the default untuned raw Triton plan. The native component test covered
  eight token counts and verified exact changed-input Graph replay against
  eager outputs, with relative L2 errors of 0.0447 and 0.0457 against a
  dequantized reference. The installed Plugin passes 45 focused CPU tests.
- Core `feacfee7688bbc877beca4210006a859b45272c5` and Adapter
  `7f8ae91a4b5990d2525fbbfc8b3714d82bc168b7` were reused. The
  Plugin wheel was built from `714e2f0cfaaff977ac45b9e902a8a655aec6364e`
  plus the scoped changes in this commit. Runtime paths, loaded native
  mappings, wheel and provider hashes and checkpoint digests are retained
  in the evidence manifest.

## Serving acceptance

- Both engines served real requests with disk fallback disabled. Each TP rank
  mapped 1,360 target tensors and 29 draft tensors. The daemon recorded 347
  target aliases and 7 draft aliases per rank. All eight producer socket
  inodes, listeners and owner start identities matched across the engine-only
  restart. Both engines exited normally.
- The engines captured FULL and PIECEWISE Graphs. Restart logs show prefill
  captures, runtime FULL and PIECEWISE use and positive MTP acceptance.
  After the prefix probes the API exported 211 accepted tokens out of
  243 draft tokens in 81 drafting steps. The logs also retain later MTP
  acceptance during HumanEval.
- The physical hybrid page was 2,176 tokens. For a 4,289-token common prefix
  with distinct suffixes, API and Prometheus agreed on owner, junction,
  sibling and salted cold hits of 0 / 4,288 / 4,288 / 0. Warm and cold
  sibling outputs had identical token IDs. Across the engine restart the
  arithmetic answer was correct both times and the generated token IDs
  differed. Both sequences are retained for diagnosis.
- Real disabled-thinking SSE passed HumanEval/0–15 at 16/16 with zero generated
  reasoning. The independent isolated canonical control also passed 16/16.
  Default reasoning, an automatic tool call, changed image inputs and changed
  video inputs passed the live API probes.

## Run history and device release

The first orchestration attempt stopped before preload during launcher
preparation. Two subsequent attempts recorded external GPU activity, with
one stopping an owned producer and the other stopping at the idle check.
Another attempt prepared all eight daemon caches, then its first consumer
segfaulted in RCCL `hipHostMalloc` before any IPC mapping. The qualified
retry adds RCCL INIT and ENV logging and preserves the serving configuration.
The initial component attempt also records the incompatible shuffled AITER
selection. Evidence for these attempts remains under their original paths.

The final run is
`task_dir/nmz30-vllm033-4gpu/qwen35-122b-channel-fp8.run5`.
The two final KFD and VRAM checks and socket cleanup record release of
the four physical cards.
