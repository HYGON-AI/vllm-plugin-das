# Qwen3.5-122B-A10B BF16 on BW1100 TP4 and EP4

The BW1100 four-card profile from Cookbook revision
`33b85621bbf70854e5d27b6965b3bf648d41f67c` ran on nmz30 physical cards 3, 4, 6
and 7. The target and producer both used TP4/EP4, AITER, FLASH_ATTN, HND
configuration, E4M3 KV, MTP3, 16384 batched tokens and 64 sequences. The
v0.33 hybrid prefix controls were `--enable-prefix-caching`,
`--prefix-match-unit 64` and `--enable-mamba-shared-prefix-checkpoint`. The
stock model selected align mode. [Pinned Cookbook recipe](https://github.com/HYGON-AI/inference-cookbook-das/blob/33b85621bbf70854e5d27b6965b3bf648d41f67c/docs/model-deployment/vllm/qwen3.5.md#L1450)

## Checkpoint and provider

All 39 shard sizes and SHA-256 digests matched Qwen's publication
`dc4d348443bc740c68e2d77492492c11606384d5`. The safetensors headers
matched the index and covered 250173007840 tensor bytes across 1949 tensors.
The original config, tokenizer and chat template matched the publisher. The
target has fused routed expert tensors in 48 layers. MTP has one layer with
256 separate BF16 gate, up and down projections. [Qwen checkpoint files](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5)

Core `feacfee7688bbc877beca4210006a859b45272c5` supplied the existing
binary expert mask and configuration-specific IPC interface. Adapter
`2b72be0ed3935e3d0a47519168b06ca36802e4c9` qualified the gfx938 shape
E256/local64, H3072, I1024, top-8. The local intermediate dimension remained
1024 under EP4. AITER received a 257-entry mask including Core's sentinel.
The existing Plugin payload matched `799782633cd3aeefd3830f7c4cc655861791d949`.

The previous Adapter failed the new EP4 geometry test. The candidate passed
all 99 CPU contracts. The real provider selected its raw Triton route for
the tested token counts from 1 to 16384 and used its default kernel tuning
for this shape. A one-card component check exercised all four expert
partitions with independent FP32 reference math. Relative L2 errors were
0.00398–0.00431 across two inputs, with exact eager and changed-input Graph
replay agreement. The model's producer and workers selected
`AiterUnquantizedExperts`.

## Live acceptance

Both engines mapped 1168 target and 25 draft tensors per rank with disk
fallback disabled. The producer supplied 251 target and 5 draft aliases
per rank. All eight daemons retained their process and socket identities
across the engine-only restart. Both engines answered the same arithmetic
request with `2 + 2 = 4` and identical completion token IDs for that probe.

The restarted service exercised `qwen3_coder` tool choice, `qwen3`
reasoning, and distinct red and blue image and video inputs. Request metrics
recorded PIECEWISE prefill and FULL decode Graph use, plus 1933 accepted MTP
tokens out of 2037 drafted. The live EngineCore reported four 2176-token
KV groups. API and Prometheus prefix counts were 0, 4288, 4288 and 0 for
owner, junction, sibling and salted cold probes. The 4288-token sibling
hit aligned to 64 tokens and fell inside a 2176-token physical page.

HumanEval/0–15 passed **16/16** against the **10/16** gate. All 16 real
no-thinking SSE responses finished with `stop` and carried no generated
reasoning. The independent isolated canonical control scored **16/16**.

Both engines exited 0. The producer exited 241 after deliberate termination.
Two final snapshots found each selected physical card at 3 MiB and no KFD
PID on those cards. The owned process groups were gone and the eight closed
sockets were removed from the run's directory.

The run and source, native library, checkpoint and request manifests are
under `task_dir/nmz30-vllm033-4gpu/qwen35-122b-bf16-ep.run1`.
