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
The QSA index buffer, MTP scratch and DeepStack buffers belong to each engine.
The optional pinned table provider targets AMD Qwen4Exp only.

Use tests/vllm033/test_strict_preload.py and the Adapter MoE contract tests.
Check the installed entry point, exact Core paths, both TP ranks, MTP draft,
same-producer restart, real images, prefix reuse and model quality on HCU.
Historical results from Core feacfee768 belong to the earlier implementation.

The cache key checks model components, disabled modalities, encoder sharding
and device image normalization, including processor-derived constants.
On non-first pipeline stages the key also tracks whether Runner V2 omits
the vision tower. The loader rejects missing normalization buffers.

The strict pair uses `hcu_get_source_v1`, `hcu_get_state_v4` and
`hcu_release_v1`. Restart producer and consumer together on upgrade.
On initial lookup the consumer asks for the producer's disk format, then
fingerprints its own local shards. A cached reload uses that same format.
Use auto, hf, mistral, pt or the safetensors variants. Other loaders that
cannot be fingerprinted by this protocol are rejected. Both native and
strict IPC reject the gfx936 EP8 legacy SlimQuant MOE_C layout before
loading weights. Ordinary disk serving can still use that layout.

Keep the native get_memory endpoint for draft accounting. A zero-copy reader retains its
original state socket from export through engine shutdown, including model
construction. A release with live readers is refused. If the daemon exits,
the reader reports its loss even if the socket path has already been reused.
Reload into a shared model must use the original generation. Restart both
sides on upgrade, including when moving from an earlier development build.
