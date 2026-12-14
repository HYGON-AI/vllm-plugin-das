# HCU strict preload for OpenDAS vLLM 0.33

Use stock OpenDAS Core 6d95a597 with the paired Adapter and Plugin. Install
both packages in the same environment and refresh Plugin metadata after
changing adapter_extension/pyproject.toml. Keep Core overlays off PYTHONPATH.
For both vllm preload and vllm serve append hcu-strict-preload to the existing
HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES comma-separated list. Retain model
capabilities, draft settings and topology. Use --load-format ipc_cache and
--model-loader-extra-config '{"mode":"zero_copy","fallback":false}' on serve,
including the existing socket_dir where applicable.

The explicit selection retains the ipc_cache name for Core draft routing
and external weight accounting. Consumer and producer must be upgraded
together. Restart the owned producer on a fresh socket before changing
versions. Omit this capability in fresh processes for the native loader.
The generation and host FD protocol is private to the pair. File metadata,
effective PLE layout and Engram configuration are part of the identity.
The QSA index buffer, MTP scratch and DeepStack buffers belong to each engine.
The optional pinned table provider targets AMD Qwen4Exp only.

Use tests/vllm033/test_strict_preload.py and the Adapter MoE contract tests.
Check the installed entry point, exact Core paths, both TP ranks, MTP draft,
same-producer restart, real images, prefix reuse and model quality on HCU.
Historical results from Core feacfee768 belong to the earlier implementation.

The strict pair uses hcu_get_state_v2 and hcu_release_v1. Keep the native
get_memory endpoint for draft accounting. A zero-copy reader retains its
original state socket from export through engine shutdown, including model
construction. A release with live readers is refused. If the daemon exits,
the reader reports its loss even if the socket path has already been reused.
Reload into a shared model must use the original generation. Restart both
sides on upgrade, including when moving from an earlier development build.
