# HCU strict preload for OpenDAS vLLM 0.33

Use stock OpenDAS Core 6d95a597 with the paired Adapter and Plugin. Install
both packages in the same environment and refresh Plugin metadata after
changing adapter_extension/pyproject.toml. Keep Core overlays off PYTHONPATH.

Ordinary `vllm serve` needs no Adapter capability or extension settings.
The plugin registers channel quantization names during discovery. Core selects
the requested quantization after checking the checkpoint. The AITER EP4
method is gated by backend, hardware, expert geometry and parallel topology.
Neither registration replaces the native IPC loader.

Only for the private strict IPC protocol, explicitly select the
`das_hcu_strict_preload` extension on both `vllm preload` and `vllm serve`
(`HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS=das_hcu_strict_preload`).
Keep draft settings and topology consistent. Use --load-format ipc_cache and
--model-loader-extra-config '{"mode":"zero_copy","fallback":false}' on serve,
including the existing socket_dir where applicable.

The explicit selection retains the ipc_cache name for Core draft routing
and external weight accounting. Consumer and producer must be upgraded
together. Restart the owned producer on a fresh socket before changing
versions. Omit this extension in fresh processes for the native loader.
The generation and host FD protocol is private to the pair. File metadata,
effective PLE layout and Engram configuration are part of the identity.
Qwen4Exp binds EOS at construction and derives hash multipliers from the
seed. Changing either requires a new daemon and a newly constructed model.
A retry cannot publish a different lookup layout under the old key. IPC
and disk fallback models retain the original lookup identity for reloads
and Worker updates, even when the table shapes stay the same.
The QSA index buffer, MTP scratch and DeepStack buffers belong to each engine.
The optional pinned table provider targets ROCm Qwen4Exp only. Core and
the Qwen4 compatibility model resolve the same pinned allocator at model
construction time. CPU-offloaded PLE tables require zero_copy mode.
With Channel INT8, explicit and inferred INT8 tables use the same shard
checks. The producer checks local coverage of both weights and row scales.
The consumer maps the two host allocations and rebuilds both UVA views.

For private Qwen4Exp models, dense NCCL updates stage local PLE rows on
the host until the Worker drains the broadcast. Whole tables and split
shards share the same coverage checks. Each TP rank checks every row scale
after conversion to the destination dtype, including rows owned by peers.
Missing or duplicate rows and invalid scales reject the update before any
staged PLE table is replayed. Disk and rank-specific loads check local rows.

The broadcast also stages the optional hash multipliers, per-head vocabulary
sizes and offsets. Core receives them only after all PLE tables pass validation.
Omitted buffers retain their previous values. The Worker keeps the original
values of supplied hash buffers until finish succeeds and restores them on
abort. This does not provide general rollback of model weights after replay.

When embedding_across_dp is enabled, TP and DP ranks jointly select the PLE
vocabulary range. An existing model cannot change its DP size or rank on
reload. Rebuild it on the new rank even if the local table shape matches.

Use tests/vllm033/test_strict_preload.py and the Adapter MoE contract tests.
Check the installed entry point, exact Core paths, both TP ranks, MTP draft,
same-producer restart, real images, prefix reuse and model quality on HCU.
Historical results from Core feacfee768 belong to the earlier implementation.

The cache key checks model components, disabled modalities, encoder sharding
and device image normalization, including processor-derived constants.
On non-first pipeline stages the key also tracks whether Runner V2 omits
the vision tower. The loader rejects missing normalization buffers.
Each PP rank checks the total layer count and the local start and end
indices calculated by Core. Equivalent splits share a key. A different
range fails before tensor export, allowing disk fallback when configured.

The strict pair uses `hcu_get_source_v3`, `hcu_get_state_v12` and
`hcu_release_v1`. Restart producer and consumer together on upgrade.
Before accepting the disk format, the consumer checks the checkpoint
directory identity (or remote model ID), architecture, model type, revision
and target/draft role. With fallback enabled, an unavailable or unrelated
producer leaves Core's auto selection in effect. A matching producer's
format survives a stale cache or failed mapping. Failed preload, IPC mapping
or disk fallback restores the previous Attention and MoE registrations in
place. A retry with the same compilation config can reuse the failed
attempt's layer names without losing registrations from earlier models.

The key also checks attention geometry, including query and KV head counts,
head widths, output gating and ordered layer types. The Qwen3.5 output gate
defaults to enabled. A change in Gemma3 layer order can swap local and global
RoPE tables of identical shape. Draft models that inherit the target layer
order must also agree after construction. Failed attempts restore the original
layer lists and RoPE settings before retrying. This ensures Cohere EAGLE
prepends the target layers only once on disk fallback. Successful IPC loads
keep the resolved layout for reload checks.

Before mapping or reloading, the consumer checks unquantized QKV projection
shapes and compares Core's post-construction RoPE fingerprint, per-layer
rotary parameters, non-persistent table shapes and aliases.
IPC construction uses a private RoPE cache so a failed attempt cannot leave
meta tensors for a disk retry or overwrite tables owned by an existing model.

The key includes linear bias switches (including `attention_bias`, `qkv_bias`
and `mlp_bias`) on model, text and vision configurations. A mismatch prevents export. With fallback enabled
the service loads its own configuration from disk. Before mapping or
reloading, the consumer also checks bias presence on unquantized vLLM
linear layers and PyTorch `Linear` modules.

The producer owns each device IPC counter until it sends the state frame.
The consumer returns unopened counters on rejection, including before a
copy-mode release. Once PyTorch opens or reuses storage it handles that
counter. The consumer closes unused host descriptors on the same paths.

Reload rejects meta destinations and views whose strides cannot guarantee
non-overlapping writes. After opening all sources it compares byte ranges
on each device. A write must not overlap another destination or any staged
source. Tied parameters are written once. Disjoint slices, including even
and odd columns, can share storage. If stride analysis cannot prove separation,
the loader checks up to 4096 contiguous blocks per view and rejects larger
ambiguous cases. It rechecks checkpoint identity before the first copy.

The final copy follows Core's inference-only reload semantics. Updating
the existing storage via `target.data.copy_(source)` preserves the tensor
identity, address and version expected by AITER FP8. Ordinary in-place
edits outside reload still invalidate versioned bindings. Inference tensors
have no version counter and retain the existing storage checks.

Preflight and import failures leave the target unchanged. Staging keeps
mappings without a full backup of the model. A device failure during the copy phase requires
discarding the model and restarting the engine.

The key includes the resolved tie_word_embeddings flags on the model and
text configs, along with Core's checkpoint-based untying decision. When
the local stage contains one token embedding and one output head, the
loader checks their alias relationship before mapping or reloading.

The key also covers logical vocabulary sizes (including Core's effective
size), vision position counts and patch geometry. The loader checks names,
kinds, shapes and dtypes of all shared parameters and buffers before the
first registration or reload write. Each rank compares its local tensors,
including TP padding and any table present on only one PP stage. Private
runtime buffers remain excluded.

For quantizers that support preprocessed weights, the producer records
the layout changes observed while loading and packing. Initial mapping
checks both the consumer's original layout and the exported packed layout
for the same quantizer. Reload compares packed tensors directly.

An IPC load and a successful disk fallback both record the model's logical
vocabulary, attention geometry, linear biases, embedding sharing, resolved
RoPE parameters, TP/PP/DP placement, local layer range and multimodal tower
layout. Reload rechecks the encoder TP mode, normalization parameters
and PP tower placement after importing all tensors and before the first
write. It checks live TP, PP and DP groups whenever initialized. Standalone
reloads use the key for placement if groups are absent and for runner
selection if no runtime is active. A disk fallback keeps no daemon key.
A later loader compares its key
with the model snapshot even if TP padding hides a vocabulary change.
The Plugin also checks the snapshot through the Adapter's pre-mutation
callback before updates that bypass the IPC loader. It checks a private
target against its model config and a private draft against the Worker's
draft_model_config with Core's apply_draft_overrides applied to the runtime
before Core retargets the transfer engine. Missing draft
configuration or a layout mismatch prevents transfer. The shared storage
and shared LM head safeguards still run first.

The daemon validates the original quantization key on every construction
attempt, after construction and processing, and before exporting handles.
The consumer checks the key after receiving state and the resolved quantizer
before and after tensor import. After Core postprocessing it checks the key,
packed layout, model geometry and resolved RoPE again. For MiniMax W4A8
this includes the selected expert backend and the processed row order.
Only then does it release a successful copy or start the zero-copy watcher.
A rejected mapping closes its socket without starting a watcher. A rejected
copy releases the daemon once if it falls back to disk, after cleaning up
the received entries. With fallback disabled, the cache remains available.
Restart the daemon if its quantization configuration changes.

Models built by this loader, including disk fallbacks, retain the original
quantization method, effective checkpoint and runtime quantization hash,
MoE backend, linear backend and per-quantization overrides. Fresh and reused
loaders compare that snapshot with the requested key and live config before
GET_STATE and again before the first write. A standalone reload without an
active vLLM context uses the cached kernel settings. A quantized target
without a snapshot requires a new model load. An external target without a
snapshot is eligible only when the key and caller both specify no quantization.
The loader still checks the effective quantization hash and active backends
against the request key before fetching and before writing.
For example, switching MiniMax
M3.1 W4A8 from HIPC split rows to Bolt interleaved rows requires rebuilding
the model even when all tensor names, shapes and dtypes are identical.
These checks are local to the consumer. The wire command remains v12.

Primary files follow the model's own patterns and PT fallback policy.
Both sides defer checkpoint hashing until selection, so explicit PT loading
does not parse unrelated root safetensors or their index.
For Cosmos3 and Cosmos3 Edge this includes transformer/ and vision_encoder/
shards. The fingerprint uses relative paths to distinguish same-named files
in different directories.

The key includes the ordered secondary sources declared by the model,
including D3 readout weights and the Kimi-Audio Whisper subfolder. Each side
resolves these files under its own local checkpoint root. Use disk loading
for external secondary repositories or non-repeatable source iterators.
The producer rechecks the files after loading. The consumer checks the
model's declarations before mapping or reloading weights. Both fresh and
reused loaders recheck the primary and secondary sources after the reload
response arrives, before copying the first tensor. If they changed during
the request, the loader closes received descriptors and leaves the target
parameters and buffers untouched.

Use auto, hf, mistral, pt or the safetensors variants. Other loaders that
cannot be fingerprinted by this protocol are rejected. Both native and
strict IPC reject the gfx936 EP8 legacy SlimQuant MOE_C layout before
loading weights. Ordinary disk serving can still use that layout.

Keep the native get_memory endpoint for draft accounting. A zero-copy reader retains its
original state socket from export through engine shutdown, including model
construction. A release with live readers is refused. If the daemon exits,
the reader reports its loss even if the socket path has already been reused.
The Adapter Worker rejects reload_weights and weight transfer updates
to shared zero_copy weights before any write, including draft updates.
Use copy mode or a private disk load for mutable weights. Zero-copy
serving requires the Adapter mutation guard on a supported uni/mp worker.
Direct IPC loader refreshes must use the original generation. Restart both
sides on upgrade, including when moving from an earlier development build.
