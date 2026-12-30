# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCU weight producer. Core retains placement, startup, locking and teardown."""
import itertools
import socket
from collections.abc import Iterator
from copy import copy
from dataclasses import replace
from uuid import uuid4

import torch
from vllm.distributed import get_dp_group, model_parallel_is_initialized
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_cache import daemon as native
from vllm.model_executor.model_loader.weight_cache.protocol import (
    check_ipc_quant_support, get_current_device_uuid, hash_rope_parameters, recv_msg, send_msg,
)
from vllm.model_executor.model_loader.weight_cache.utils import export_model_attrs

from .host_weights import export_host_weights, get_host_weight_handle
from .model import packing_matches, prepare_ple, private_buffers, quant_layout, rollback_model_on_error
from .protocol import (
    GET_SOURCE, GET_STATE, RELEASE, PrimarySource, QuantLayout, TensorEntry, WeightCacheKey,
    attention_layout, bias_layout, changed_biases, defer_checkpoint, embedding_layout, hash_checkpoint,
    close_entries, constructed_embedding_layout, model_identity, multimodal_layout,
    pp_layer_range, rotary_signature,
    secondary_identity, secondary_sources,
)

logger = init_logger(__name__)


def _cacheable_buffers(model: torch.nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield buffers that are safe to share across engine processes."""
    private = {
        f"{prefix}.{name}" if prefix else name
        for prefix, module in model.named_modules(remove_duplicate=False)
        for name in private_buffers(module)
    }
    for name, buffer in model.named_buffers(remove_duplicate=False):
        if name not in private:
            yield name, buffer


def export_entries(
    model: torch.nn.Module,
) -> tuple[dict[str, TensorEntry], dict[str, str]]:
    """Export a model's tensors, preserving tied-parameter aliases.

    ``named_parameters``/``named_buffers`` are iterated with
    ``remove_duplicate=False`` so tied weights (e.g. ``lm_head.weight`` sharing
    storage with ``embed_tokens.weight``) are not silently dropped. Each unique
    tensor is exported once per call; every additional name that refers to the same
    tensor object is recorded in the returned alias map so the client can
    re-establish the shared identity instead of allocating uninitialized
    memory for it.

    CUDA reduction arguments must be exported separately for each consumer so
    that PyTorch registers a reference for each IPC mapping's lifetime.

    Returns:
        A ``(entries, aliases)`` pair where ``entries`` maps a canonical name to
        its ``TensorEntry`` and ``aliases`` maps each duplicate name to its
        canonical name.

    """
    entries: dict[str, TensorEntry] = {}
    aliases: dict[str, str] = {}
    canonical_by_id: dict[int, str] = {}

    def _add(name: str, tensor: torch.Tensor, kind: str) -> None:
        canonical = canonical_by_id.get(id(tensor))
        if canonical is not None:
            aliases[name] = canonical
            return
        canonical_by_id[id(tensor)] = name
        entry = entries[name] = TensorEntry.from_tensor(tensor, kind)
        if kind == "buffer":
            prefix, _, leaf = name.rpartition(".")
            if "cos_sin_" in leaf:
                entry.rotary_signature = rotary_signature(model.get_submodule(prefix))

    try:
        for name, param in model.named_parameters(remove_duplicate=False):
            _add(name, param, "param")
        # named_buffers includes non-persistent buffers (e.g. rotary embedding
        # caches) that state_dict would miss.
        for name, buffer in _cacheable_buffers(model):
            if name in entries or name in aliases:
                continue
            _add(name, buffer, "buffer")
    except BaseException:
        close_entries(entries)
        raise
    return entries, aliases


def exported_weight_bytes(model: torch.nn.Module | None) -> int:
    """Bytes of the distinct CUDA storages an engine maps from this model.

    This is the memory the engine would otherwise allocate for the weights
    itself. ``memory_allocated()`` also counts daemon-only state the engine
    never maps (communication buffers, warmup workspaces, tensors outside
    parameters/buffers that the engine rebuilds itself), so reporting it
    would shrink the engine's KV cache below that of a disk load.
    """
    if model is None:
        return 0
    storages: dict[int, int] = {}
    for tensor in itertools.chain(
        model.parameters(), (buffer for _, buffer in _cacheable_buffers(model))
    ):
        if tensor.is_cuda:
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


class WeightCacheDaemon(native.WeightCacheDaemon):
    def __init__(self, vllm_config, *args, **kwargs):
        # Native __init__ fingerprints the checkpoint before create_model
        # declares its selectors. Hide only the path in private config copies.
        view = copy(vllm_config)
        view.model_config = defer_checkpoint(vllm_config.model_config)
        spec = getattr(vllm_config, "speculative_config", None)
        if getattr(spec, "draft_model_config", None) is not None:
            view.speculative_config = copy(spec)
            view.speculative_config.draft_model_config = defer_checkpoint(spec.draft_model_config)
        super().__init__(view, *args, **kwargs)
        if self.vllm_config is view:
            self.vllm_config = vllm_config
        else:
            # Core made a per-DP-rank config. Keep its parallel placement.
            self.vllm_config.model_config = vllm_config.model_config
            self.vllm_config.speculative_config = spec
        self.model_config = spec.draft_model_config if self.is_draft else vllm_config.model_config
        self.generation = uuid4().hex
        self._checkpoint_model = self.model_config.model
        self.cache_key = WeightCacheKey.extend(
            self.cache_key, self.model_config, vllm_config.engram_config,
            load_format=vllm_config.load_config.load_format, primary=None,
            use_v2_model_runner=vllm_config.use_v2_model_runner,
        )

    def _checkpoint(self, primary):
        return hash_checkpoint(
            self._checkpoint_model, self.cache_key.load_format, self.cache_key.revision,
            source=primary,
        ) or self._checkpoint_model

    def _secondary_identity(self, model):
        return secondary_identity(
            self._checkpoint_model, self.cache_key.load_format,
            secondary_sources(model, self._checkpoint_model),
        )

    def _load_model(self):
        # Follow Core 0.33 get_model ordering. Only the constructed model
        # declares its file selection rules, and we must snapshot before I/O.
        config = self.vllm_config
        loader = native.get_model_loader(config.load_config)
        load_device = config.load_config.device
        device = torch.device(config.device_config.device if load_device is None else load_device)
        native.init_workspace_manager(device)
        with native.set_default_torch_dtype(self.model_config.dtype):
            with device:
                model = loader.create_model(config, self.model_config)
            if embedding_layout(self.model_config) != self._expected_embeddings:
                raise RuntimeError("Embedding sharing changed during preload construction")
            check_ipc_quant_support(model)
            self._check_load_layout()
            if self.cache_key.is_draft:
                # EagleCohere prepends the target layer types during construction.
                # Compare both the original request and the resolved draft layout.
                self._draft_layout = attention_layout(self.model_config)
            primary = PrimarySource.from_model(model)
            self.cache_key = replace(
                self.cache_key, primary=primary, checkpoint=self._checkpoint(primary),
                secondary_weights=self._secondary_identity(model),
            )
            before = quant_layout(model)
            loader.load_weights(model, self.model_config)
            native.process_weights_after_loading(model, self.model_config, device)
        # Only transformations observed during a successful load may differ
        # from the meta layout. Never infer exceptions from a later export.
        after = quant_layout(model)
        self._quant_changes = {
            name: (before.get(name), after.get(name)) for name in before.keys() | after.keys()
            if before.get(name) != after.get(name)
        }
        return model.eval()

    def get_model(self):
        with rollback_model_on_error(self.vllm_config, self.model_config):
            return self._load_and_validate_model()

    def _quantization_matches(self):
        actual = QuantLayout.from_config(self.model_config, self.vllm_config.kernel_config)
        return actual == QuantLayout.from_key(self.cache_key)

    def _tower_mismatch(self):
        key = self.cache_key
        mm = multimodal_layout(self.model_config)
        if mm != key.multimodal_layout:
            return "multimodal_layout"
        skip = bool(mm and key.pp_rank > 0 and self.vllm_config.use_v2_model_runner)
        if skip != key.skip_pp_tower:
            return "skip_pp_tower"
        return None

    def _ple_placement_mismatch(self):
        key = self.cache_key
        if (key.ple_config_hash is not None
                and getattr(self.vllm_config.engram_config, "embedding_across_dp", False)
                and model_parallel_is_initialized()):
            dp = get_dp_group()
            if dp.world_size != key.dp_size:
                return "dp_size"
            if dp.rank_in_group != key.dp_rank:
                return "dp_rank"
        return None

    def _check_load_layout(self):
        # Retries reuse the daemon's original key. Updating that key in place
        # would also change the contract for clients already using the daemon.
        if changed := self._ple_placement_mismatch():
            raise RuntimeError(f"IPC PLE {changed} changed; restart the daemon")
        if changed := self.cache_key.lookup_mismatch(self.model_config, self.vllm_config):
            raise RuntimeError(f"IPC {changed} changed; restart the daemon")
        if not self._quantization_matches():
            raise RuntimeError("IPC quantization layout changed; restart the daemon")

    def _load_and_validate_model(self):
        self._check_load_layout()
        requested = getattr(self, "_loaded_embeddings", self.cache_key.tie_word_embeddings)
        if embedding_layout(self.model_config) != requested:
            raise RuntimeError("Embedding sharing changed before preload")
        self._expected_embeddings = constructed_embedding_layout(self.model_config)
        prepare_ple(self.vllm_config, self.model_config)
        with export_host_weights():
            model = self._load_model()
        # Core checks before loading. A post-load backend choice such as
        # gfx936 EP8 legacy MOE_C can revoke IPC support before publication.
        check_ipc_quant_support(model)
        if model_identity(self.model_config, self.cache_key.is_draft) != self.cache_key.model_id:
            raise RuntimeError("Model or revision changed during preload")
        if self._secondary_identity(model) != self.cache_key.secondary_weights:
            raise RuntimeError("Secondary weights changed during preload")
        key = self.cache_key
        if attention_layout(self.model_config) != getattr(self, "_draft_layout", key.attention_layout):
            raise RuntimeError("attention_layout changed during preload")
        if changed := changed_biases(bias_layout(self.model_config), key.linear_biases):
            raise RuntimeError(f"{changed} changed during preload")
        if embedding_layout(self.model_config) != self._expected_embeddings:
            raise RuntimeError("Embedding sharing changed during preload")
        if pp_layer_range(self.model_config, key.pp_rank, key.pp_size) != key.pp_layers:
            raise RuntimeError("PP layer range changed during preload")
        if changed := self._tower_mismatch():
            raise RuntimeError(f"Multimodal layout changed during preload ({changed})")
        primary = PrimarySource.from_model(model)
        if primary != self.cache_key.primary or self._checkpoint(primary) != self.cache_key.checkpoint:
            raise RuntimeError("Checkpoint changed during preload; restart the daemon")
        self._check_load_layout()
        if not packing_matches(model, self.model_config, processed=True):
            raise RuntimeError("Packed quantization layout differs from the daemon key")
        self.loaded_rope_parameters_hash = hash_rope_parameters(self.model_config)
        self._loaded_embeddings = self._expected_embeddings
        return model

    def _handle_connection(self, conn: socket.socket) -> None:
        request = recv_msg(conn)
        cmd = request.get("cmd")
        generation = request.get("daemon_generation")
        if cmd == RELEASE and generation != self.generation:
            send_msg(conn, {"status": "wrong_generation"})
            return
        if cmd == GET_SOURCE:
            # The engine only knows its own load format (ipc_cache). Never
            # supply a trusted fingerprint or a producer-local file path.
            send_msg(conn, {
                "status": "ok", "format": self.cache_key.load_format,
                "model_id": self.cache_key.model_id, "primary": self.cache_key.primary,
                "sources": tuple(spec for spec, _ in self.cache_key.secondary_weights),
            })
            return
        if cmd == GET_STATE:
            if generation is not None and generation != self.generation:
                send_msg(conn, {"status": "wrong_generation"})
                return
            self._handle_get_state(conn, request)
        elif cmd == "get_memory":
            send_msg(
                conn,
                {
                    "status": "ok",
                    "memory_bytes": exported_weight_bytes(self.model),
                },
            )
        elif cmd == RELEASE:
            self._prune_watchers()
            if self._watchers:
                send_msg(conn, {"status": "in_use"})
                return
            self._handle_release(conn)
        else:
            send_msg(conn, {"status": "error", "message": f"Unknown command {cmd!r}"})

    def _handle_get_state(self, conn: socket.socket, request: dict) -> None:
        client_key = request.get("cache_key")
        if not isinstance(client_key, WeightCacheKey):
            send_msg(conn, {"status": "error", "message": "Missing cache_key"})
            return
        key = self.cache_key
        resolved = getattr(self, "_draft_layout", key.attention_layout)
        if key.is_draft and request.get("is_reload"):
            key = replace(key, attention_layout=resolved)
        # Initial clients present the original request. In-place reloads use
        # the already constructed model, including its resolved text flags.
        embeddings = getattr(self, "_loaded_embeddings", key.tie_word_embeddings)
        if request.get("is_reload"):
            key = replace(key, tie_word_embeddings=embeddings)
        mismatched = key.mismatched_fields(client_key)
        if ("tie_word_embeddings" not in mismatched
                and embedding_layout(self.model_config) != embeddings):
            mismatched.append("tie_word_embeddings")
        if ("attention_layout" not in mismatched
                and attention_layout(self.model_config) != resolved):
            mismatched.append("attention_layout")
        current = (client_key.linear_biases if "linear_biases" in mismatched
                   else bias_layout(self.model_config))
        mismatched.extend(changed_biases(self.cache_key.linear_biases, current))
        loaded_rope = getattr(self, "loaded_rope_parameters_hash", self.cache_key.rope_parameters_hash)
        if (request.get("is_reload") and "rope_parameters_hash" in mismatched
                and client_key.rope_parameters_hash == loaded_rope):
            mismatched.remove("rope_parameters_hash")
        if ("rope_parameters_hash" not in mismatched
                and hash_rope_parameters(self.model_config) != loaded_rope):
            mismatched.append("rope_parameters_hash")
        if not mismatched and self.model is not None:
            if changed := self._tower_mismatch():
                mismatched.append(changed)
            if changed := self._ple_placement_mismatch():
                mismatched.append(changed)
            if changed := key.lookup_mismatch(self.model_config, self.vllm_config):
                mismatched.append(changed)
            if (not self._quantization_matches()
                    or not packing_matches(self.model, self.model_config, processed=True)):
                mismatched.append("quantization")
        if mismatched:
            logger.warning("WeightCacheKey mismatch on fields: %s", mismatched)
            send_msg(conn, {"status": "mismatch", "fields": mismatched})
            return
        if self.model is None:
            send_msg(conn, {"status": "error", "message": "Weights were released"})
            return
        mode = request.get("mode")
        if mode not in ("copy", "zero_copy"):
            send_msg(conn, {"status": "unsupported_mode", "message": "Invalid IPC mode"})
            return
        if mode == "copy" and any(
            get_host_weight_handle(tensor) is not None
            for tensor in itertools.chain(
                self.model.parameters(),
                (tensor for _, tensor in _cacheable_buffers(self.model)),
            )
        ):
            send_msg(
                conn,
                {
                    "status": "unsupported_mode",
                    "message": "Pinned host weights require zero_copy IPC mode",
                },
            )
            return
        gpu_uuid = get_current_device_uuid()
        entries, aliases = export_entries(self.model)
        try:
            send_msg(
                conn,
                {
                    "status": "ok",
                    "entries": entries,
                    "aliases": aliases,
                    "attrs": export_model_attrs(self.model),
                    "loaded_rope_hash": loaded_rope,
                    "loaded_attention_layout": resolved,
                    "quant_changes": ({} if request.get("is_reload")
                                      else getattr(self, "_quant_changes", {})),
                    "gpu_uuid": gpu_uuid,
                    "daemon_generation": self.generation,
                },
            )
        except BaseException:
            close_entries(entries)
            raise
        # Once the frame is sent, only the consumer may release its counters.
        for tensor in entries.values():
            if tensor.host_weight is not None:
                tensor.host_weight.send(conn)
        if mode == "zero_copy" and not request.get("is_reload"):
            # serve_forever handles requests serially. Retain the original
            # connection before accepting any release, including while the
            # reader is still building. Failed sends never leave a watcher.
            self._prune_watchers()
            self._watchers.append(conn.dup())
        logger.info_once(
            "Weight cache %s daemon rank %d sent %d tensors (+%d aliases) to engine",
            self.role,
            self.global_rank,
            len(entries),
            len(aliases),
        )
