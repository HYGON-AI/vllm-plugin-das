# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the native role, fallback, metadata and loading rules for ipc_cache."""
import socket
import threading
from collections import UserDict
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain

import torch
from vllm.config import CacheConfig, KernelConfig, ModelConfig, ParallelConfig
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group, get_pp_group, get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_cache import ipc_loader as native
from vllm.model_executor.model_loader.weight_cache.protocol import (
    CacheConfigMismatchError, WeightCacheUnavailableError, hash_rope_parameters, recv_msg, send_msg,
)

from .model import (
    local_tensors, prepare_ple, private_buffers, quant_method_id, restore_private_state,
    rollback_layout_on_error,
)
from .protocol import (
    DISK_FORMATS, GET_SOURCE, GET_STATE, RELEASE, UnsupportedWeightCacheModeError,
    PrimarySource, model_identity, secondary_identity, secondary_sources,
    WeightCacheKey, WeightCacheState, attention_layout, bias_layout, changed_biases,
    embedding_layout, hash_checkpoint, multimodal_layout, pp_layer_range, rotary_signature,
)

logger = init_logger(__name__)


class _RopeCaches(UserDict):
    """Route Core get_rope calls on the building thread to a private dict."""

    def __init__(self, original):
        self.original = original
        self.local = threading.local()
        self.users = 0

    @property
    def data(self):
        return getattr(self.local, "cache", self.original)


_rope_lock = threading.RLock()


@contextmanager
def _isolated_rope_cache():
    # Core keys omit device. Even a successful mapping must not replace the
    # buffers of an existing model, or expose IPC storage to a disk loader.
    from vllm.model_executor.layers import rotary_embedding as rotary

    with _rope_lock:
        caches = rotary._ROPE_DICT
        if not isinstance(caches, _RopeCaches):
            caches = rotary._ROPE_DICT = _RopeCaches(caches)
        caches.users += 1
        previous = getattr(caches.local, "cache", None)
        caches.local.cache = {}
    try:
        yield
    finally:
        with _rope_lock:
            if previous is None:
                del caches.local.cache
            else:
                caches.local.cache = previous
            caches.users -= 1
            if not caches.users and rotary._ROPE_DICT is caches:
                rotary._ROPE_DICT = caches.original


def _check_rotary_buffers(model, state, model_config):
    """Preflight even non-persistent and tied tables before Core writes."""
    if (hash_rope_parameters(model_config) != state.loaded_rope_hash
            or getattr(model, "_hcu_ipc_rope_hash", state.loaded_rope_hash) != state.loaded_rope_hash):
        raise CacheConfigMismatchError("RoPE parameters changed before mapping or reload")
    expected, sources = {}, {}
    for prefix, module in model.named_modules(remove_duplicate=False):
        rotary = type(module).__module__.startswith("vllm.model_executor.layers.rotary_embedding")
        for leaf, buf in module.named_buffers(recurse=False, remove_duplicate=False):
            if not rotary and "cos_sin_" not in leaf:
                continue
            if leaf in private_buffers(module):
                continue
            name = f"{prefix}.{leaf}" if prefix else leaf
            expected[name] = buf
            canonical = state.aliases.get(name, name)
            if sources.setdefault(id(buf), canonical) != canonical:
                raise CacheConfigMismatchError(f"IPC RoPE shared buffer mismatch for {name}")
            entry = state.entries.get(canonical)
            if (entry is None or entry.kind != "buffer"
                    or (name in state.aliases and name in state.entries)
                    or not entry.matches_shape(buf)
                    or ("cos_sin_" in leaf and entry.rotary_signature != rotary_signature(module))):
                raise CacheConfigMismatchError(f"IPC RoPE buffer mismatch for {name}")
    for name, buf in expected.items():
        if name in state.aliases and expected.get(state.aliases[name]) is not buf:
            raise CacheConfigMismatchError(f"IPC RoPE alias mismatch for {name}")
    for name in chain(state.entries, state.aliases):
        if "cos_sin_" in name.rpartition(".")[2] and name not in expected:
            raise CacheConfigMismatchError(f"Unexpected IPC RoPE buffer {name}")


def _check_linear_layout(model, state):
    """Core can register an extra bias or materialize a missing meta parameter."""
    from vllm.model_executor.layers.linear import (
        LinearBase, QKVParallelLinear, UnquantizedLinearMethod,
    )

    for prefix, layer in model.named_modules(remove_duplicate=False):
        plain = isinstance(layer, LinearBase) and isinstance(
            getattr(layer, "quant_method", None), UnquantizedLinearMethod
        )
        if not plain and not isinstance(layer, torch.nn.Linear):
            continue
        # Core can replace parameters by name even if their shapes differ.
        # Quantized projections may use a post-processed storage layout.
        qkv = plain and isinstance(layer, QKVParallelLinear)
        for leaf in (("weight", "bias") if qkv else ("bias",)):
            name = f"{prefix}.{leaf}" if prefix else leaf
            target = getattr(layer, leaf, None)
            entry = state.entries.get(state.aliases.get(name, name))
            if target is None:
                valid = name not in state.entries and name not in state.aliases
            else:
                valid = (
                    entry is not None and entry.kind == "param"
                    and not (name in state.aliases and name in state.entries)
                    and (not qkv or entry.matches_shape(target))
                )
            if not valid:
                raise CacheConfigMismatchError(f"IPC linear parameter mismatch for {name}")


def _check_embedding_aliases(model, state, model_config, *, initial=False):
    """Compare parameter identity, including on meta where data pointers are unusable."""
    embeds, heads = {}, {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if name == "embed_tokens.weight" or name.endswith(".embed_tokens.weight"):
            embeds[name] = param
        elif name == "lm_head.weight" or name.endswith(".lm_head.weight"):
            heads[name] = param
    # PP can separate these modules. Only compare an unambiguous local pair.
    if len(embeds) != 1 or len(heads) != 1:
        return
    embed, tokens = embeds.popitem()
    head, output = heads.popitem()
    source = state.aliases.get(embed, embed)
    dest = state.aliases.get(head, head)
    if source not in state.entries or dest not in state.entries:
        raise CacheConfigMismatchError("Missing IPC embedding or output head weight")
    # Core can re-tie equal checkpoint tensors after the producer loads them.
    if (initial and source == dest
            and getattr(model_config, "word_embeddings_untied_by_checkpoint", False)):
        return
    if (source == dest) != (tokens is output):
        raise CacheConfigMismatchError("IPC embedding and output head aliases differ")


def _check_tensor_layout(model, state, *, initial):
    """Preflight the entire local shard before Core registers or copies anything."""
    entries, aliases = state.entries, state.aliases
    expected = {}
    canonical = {}
    for name, module, tensor, layout in local_tensors(model):
        expected[name] = layout
        # Initial mapping can re-tie checkpoint weights, but it must not
        # split one target across two sources. Reload uses deduplicated names.
        source = aliases.get(name, name)
        if canonical.setdefault(id(tensor), source if initial else name) != source:
            raise CacheConfigMismatchError(f"IPC alias mismatch for {name}")

    if initial and state.quant_changes:
        # Packed layouts are allowed only for the same capable quantizer
        # with identical constructor shapes. Reload already targets packed data.
        modules = dict(model.named_modules(remove_duplicate=False))
        for name, (before, after) in state.quant_changes.items():
            module = modules.get(name.rpartition(".")[0])
            method = quant_method_id(module)
            original = (method, expected[name]) if name in expected else None
            if (method is None or original != before
                    or (after is not None and after[0] != method)):
                raise CacheConfigMismatchError(f"IPC quantization layout mismatch for {name}")
            if after is None:
                expected.pop(name)
            else:
                expected[name] = after[1]

    for name, layout in expected.items():
        entry = entries.get(aliases.get(name, name))
        if entry is None or entry.layout() != layout:
            raise CacheConfigMismatchError(f"IPC tensor layout mismatch for {name}")
    for name in chain(entries, aliases):
        if name not in expected or (name in entries and name in aliases):
            raise CacheConfigMismatchError(f"Unexpected IPC tensor {name}")


def _preflight(model, state, model_config, *, initial):
    _check_rotary_buffers(model, state, model_config)
    _check_linear_layout(model, state)
    _check_embedding_aliases(model, state, model_config, initial=initial)
    _check_tensor_layout(model, state, initial=initial)


@contextmanager
def _model_registration(config):
    """Undo only this construction attempt before Core retries from disk."""
    compilation = getattr(config, "compilation_config", None)
    layers = getattr(compilation, "static_forward_context", {})
    moe = getattr(compilation, "static_all_moe_layers", [])
    previous_layers, previous_moe = layers.copy(), moe.copy()
    try:
        yield
    except BaseException:
        # Preserve references held by the runner and previously loaded models.
        layers.clear()
        layers.update(previous_layers)
        moe[:] = previous_moe
        raise


class IpcModelLoader(native.IpcModelLoader):
    _generation = None
    _config = None
    _watch_socket = None
    _reload_entries = None
    _reload_target = None
    _disk_format = "auto"
    _mapping_config = None

    def _fallback_load_config(self):
        # Core strips the IPC-only options but resets the format to auto.
        return replace(super()._fallback_load_config(), load_format=self._disk_format)

    def _fallback_load(self, vllm_config, model_config, prefix):
        # Mapping can fail after a successful fetch. A disk model must not
        # inherit a cached IPC identity for subsequent in-place reloads.
        self._cache_key = None
        with rollback_layout_on_error(model_config), _model_registration(vllm_config):
            return super()._fallback_load(vllm_config, model_config, prefix)

    def load_model(self, vllm_config, model_config, prefix=""):
        self._cache_key = None
        self._disk_format = "auto"
        self._config = vllm_config
        self._generation = None
        try:
            return super().load_model(vllm_config, model_config, prefix)
        except BaseException:
            self._cache_key = None
            raise
        finally:
            self._config = None
            self._disk_format = "auto"
            self._generation = None

    def _build_model(self, vllm_config, model_config, prefix, state):
        self._mapping_config = model_config
        self._generation = state.daemon_generation
        self._watch_socket = state.watch_socket
        try:
            with (
                rollback_layout_on_error(model_config),
                _model_registration(vllm_config),
                _isolated_rope_cache(),
            ):
                prepare_ple(vllm_config, model_config)
                model = super()._build_model(vllm_config, model_config, prefix, state)
                if self._cache_key is not None:
                    model._hcu_ipc_pp_layers = self._cache_key.pp_layers
                    model._hcu_ipc_rope_hash = state.loaded_rope_hash
                    model._hcu_ipc_attention_layout = self._cache_key.attention_layout
                    model._hcu_ipc_linear_biases = self._cache_key.linear_biases
                    model._hcu_ipc_embedding_layout = self._cache_key.tie_word_embeddings
                if self.mode == "zero_copy":
                    model._hcu_ipc_generation = self._generation
                return model
        except CacheConfigMismatchError:
            # Core releases a fetched copy for generic failures only.
            if self.fallback and self.mode == "copy":
                self._send_release()
            raise
        finally:
            self._mapping_config = None
            if self._watch_socket is not None:
                self._watch_socket.close()
                self._watch_socket = None
            # Failure before _apply_entries can retain the traceback and all
            # of its unconsumed PLE descriptors until much later.
            for entry in state.entries.values():
                if entry.host_weight is not None:
                    entry.host_weight.close()

    def load_weights(self, model, model_config):
        # A reload may use a fresh loader. Never copy a replacement daemon's
        # tensors into the old daemon's shared allocation.
        if self._cache_key is not None:
            # Core caches the pre-construction config, but the backing files
            # can be replaced between load_model and an in-place reload.
            self._check_sources(model, model_config, self._cache_key)
            if multimodal_layout(model_config) != self._cache_key.multimodal_layout:
                raise CacheConfigMismatchError("Multimodal layout changed before IPC reload")
            if self._cache_key.multimodal_layout and self._cache_key.pp_rank > 0:
                runtime = self._config or get_current_vllm_config_or_none()
                if runtime and runtime.use_v2_model_runner != self._cache_key.skip_pp_tower:
                    raise CacheConfigMismatchError("PP tower layout changed before IPC reload")
        self._generation = getattr(model, "_hcu_ipc_generation", None)
        self._reload_target = (model, model_config)
        try:
            return super().load_weights(model, model_config)
        finally:
            self._generation = None
            self._reload_target = None
            if self._reload_entries is not None:
                for entry in self._reload_entries.values():
                    if entry.host_weight is not None:
                        entry.host_weight.close()
                self._reload_entries = None

    def _state_for_key(self, cache_key, *, is_reload=False):
        target = self._reload_target if is_reload else None
        if target is not None:
            # A new loader may be paired with a model built under an older split.
            model, model_config = target
            layout = getattr(model, "_hcu_ipc_attention_layout", cache_key.attention_layout)
            if layout != cache_key.attention_layout:
                raise CacheConfigMismatchError("attention_layout changed before IPC reload")
            bias = getattr(model, "_hcu_ipc_linear_biases", cache_key.linear_biases)
            if changed := changed_biases(bias, cache_key.linear_biases):
                raise CacheConfigMismatchError(f"{changed} changed before IPC reload")
            layout = getattr(model, "_hcu_ipc_embedding_layout", cache_key.tie_word_embeddings)
            if layout != cache_key.tie_word_embeddings:
                raise CacheConfigMismatchError("tie_word_embeddings changed before IPC reload")
            if getattr(model, "_hcu_ipc_pp_layers", cache_key.pp_layers) != cache_key.pp_layers:
                raise CacheConfigMismatchError("PP layer range changed before IPC reload")
        state = super()._state_for_key(cache_key, is_reload=is_reload)
        # Both native reload paths copy entries directly after this call.
        # Validate outside the startup retry loop and before any copy_.
        if target is not None:
            self._check_sources(model, model_config, cache_key)
            _preflight(model, state, model_config, initial=False)
        return state

    def _check_sources(self, model, model_config, key):
        if attention_layout(model_config) != key.attention_layout:
            raise CacheConfigMismatchError("attention_layout changed before IPC mapping or reload")
        if changed := changed_biases(bias_layout(model_config), key.linear_biases):
            raise CacheConfigMismatchError(f"{changed} changed before mapping or reload")
        if embedding_layout(model_config) != key.tie_word_embeddings:
            raise CacheConfigMismatchError("tie_word_embeddings changed before mapping or reload")
        if pp_layer_range(model_config, key.pp_rank, key.pp_size) != key.pp_layers:
            raise CacheConfigMismatchError("PP layer range changed before IPC mapping or reload")
        if model_identity(model_config, self.is_draft) != key.model_id:
            raise CacheConfigMismatchError("Model or revision changed before IPC mapping or reload")
        primary = PrimarySource.from_model(model)
        if primary != key.primary:
            raise CacheConfigMismatchError("Primary weight selection changed before IPC mapping or reload")
        current = hash_checkpoint(
            model_config.model, key.load_format, key.revision, source=primary
        ) or model_config.model
        if current != key.checkpoint:
            raise CacheConfigMismatchError("Checkpoint changed before IPC mapping or reload")
        actual = secondary_identity(
            model_config.model, key.load_format, secondary_sources(model, model_config.model)
        )
        if key.secondary_weights != actual:
            raise CacheConfigMismatchError("Secondary weights changed before IPC mapping or reload")

    def _apply_entries(self, model, state, device_index):
        if self._mapping_config is not None and self._cache_key is not None:
            if self._cache_key.is_draft:
                if not state.loaded_attention_layout:
                    raise CacheConfigMismatchError("Missing resolved draft attention_layout")
                self._cache_key = replace(
                    self._cache_key, attention_layout=state.loaded_attention_layout,
                )
            self._check_sources(model, self._mapping_config, self._cache_key)
            _preflight(model, state, self._mapping_config, initial=True)
        super()._apply_entries(model, state, device_index)
        if self._config is not None:
            device = self.load_config.device or self._config.device_config.device
            restore_private_state(model, torch.device(torch.device(device).type, device_index))

    def _source_selection(self, expected_model):
        """Discover the producer's disk selection before hashing local files."""
        with self._connect(self.state_timeout_s) as conn:
            send_msg(conn, {"cmd": GET_SOURCE})
            response = recv_msg(conn)
        disk_format = response.get("format")
        if (response.get("status") != "ok" or not isinstance(disk_format, str)
                or disk_format not in DISK_FORMATS or not isinstance(response.get("sources"), tuple)):
            raise CacheConfigMismatchError("Daemon does not support strict IPC disk selection")
        if response.get("model_id") != expected_model:
            raise CacheConfigMismatchError("IPC daemon belongs to a different model or revision")
        primary = response.get("primary")
        if not isinstance(primary, PrimarySource):
            raise CacheConfigMismatchError("Missing primary weight selection")
        return disk_format, primary, response["sources"]

    def _fetch_entries(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        parallel_config: ParallelConfig,
        kernel_config: KernelConfig,
        *,
        is_reload: bool = False,
    ) -> WeightCacheState:
        dp_group = get_dp_group()
        pp_group = get_pp_group()
        runtime = self._config or get_current_vllm_config()
        expected_model = model_identity(model_config, self.is_draft)

        def select():
            return self._source_selection(expected_model)

        disk_format, primary, sources = select() if self.fallback else self._with_startup_wait(select)
        # Keep the negotiated format even if fingerprinting or mapping fails.
        if not is_reload:
            self._disk_format = disk_format
            if self.mode == "zero_copy":
                from hcu_adapter.bridges.vllm_model_load import require_model_mutation_guard

                require_model_mutation_guard(runtime)
        elif self._reload_target is not None:
            model, _ = self._reload_target
            if primary != PrimarySource.from_model(model):
                raise CacheConfigMismatchError("Primary source differs before IPC reload")
            if sources != secondary_sources(model, model_config.model):
                raise CacheConfigMismatchError("Secondary sources differ before IPC reload")
        cache_key = WeightCacheKey.from_model_config(
            model_config,
            cache_config=cache_config,
            tp_size=get_tensor_model_parallel_world_size(),
            tp_rank=get_tensor_model_parallel_rank(),
            pp_size=pp_group.world_size,
            pp_rank=pp_group.rank_in_group,
            dp_size=dp_group.world_size,
            dp_rank=dp_group.rank_in_group,
            is_draft=self.is_draft,
            enable_expert_parallel=parallel_config.enable_expert_parallel,
            expert_placement_strategy=parallel_config.expert_placement_strategy,
            kernel_config=kernel_config,
            load_format=disk_format,
            sources=sources,
            primary=primary,
            engram_config=runtime.engram_config,
            use_v2_model_runner=runtime.use_v2_model_runner,
        )
        # Recorded before model construction so that a later standalone
        # load_weights reload keys on the same pre-construction values the
        # daemon fingerprinted, unaffected by any cache_config mutation
        # during model construction.
        state = self._state_for_key(cache_key, is_reload=is_reload)
        self._cache_key = cache_key
        return state

    def _request_state(
        self, cache_key: WeightCacheKey, *, is_reload: bool = False
    ) -> WeightCacheState:
        with self._connect(self.state_timeout_s) as conn:
            send_msg(
                conn,
                {
                    "cmd": GET_STATE,
                    "daemon_generation": self._generation if is_reload else None,
                    "cache_key": cache_key,
                    "is_reload": is_reload,
                    "mode": self.mode,
                },
            )
            response = recv_msg(conn)
            status = response.get("status")
            if status == "wrong_generation":
                raise CacheConfigMismatchError("IPC reload changed daemon generation")
            if status == "error" and str(response.get("message")).startswith("Unknown command "):
                raise CacheConfigMismatchError("Daemon does not support strict IPC")
            if status == "mismatch":
                raise CacheConfigMismatchError(
                    f"WeightCacheKey mismatch on fields: {response.get('fields')}"
                )
            if status == "unsupported_mode":
                raise UnsupportedWeightCacheModeError(response["message"])
            if status != "ok":
                raise WeightCacheUnavailableError(
                    f"Weight cache daemon error: {response.get('message')}"
                )
            generation = response.get("daemon_generation")
            if not isinstance(generation, str) or not generation:
                raise CacheConfigMismatchError(
                    "Weight cache daemon did not identify the exported generation"
                )
            if is_reload and self._generation is not None and generation != self._generation:
                raise CacheConfigMismatchError("IPC reload changed daemon generation")
            self._check_gpu_uuid(response.get("gpu_uuid"))
            entries = response["entries"]
            if self.mode == "copy" and any(
                entry.host_weight is not None for entry in entries.values()
            ):
                raise UnsupportedWeightCacheModeError(
                    "Pinned host weights require zero_copy IPC mode"
                )
            try:
                for tensor in entries.values():
                    if tensor.host_weight is not None:
                        tensor.host_weight.receive(conn)
                watch = conn.dup() if self.mode == "zero_copy" and not is_reload else None
            except BaseException:
                for tensor in entries.values():
                    if tensor.host_weight is not None:
                        tensor.host_weight.close()
                raise
        if is_reload:
            self._reload_entries = entries
        return WeightCacheState(
            entries=entries,
            aliases=response.get("aliases", {}),
            attrs=response.get("attrs", {}),
            daemon_generation=generation,
            loaded_rope_hash=response.get("loaded_rope_hash"),
            loaded_attention_layout=response.get("loaded_attention_layout"),
            quant_changes=response.get("quant_changes"),
            watch_socket=watch,
        )

    def _send_release(self) -> None:
        daemon_generation = self._generation
        if daemon_generation is None:
            return
        try:
            with self._connect(self.connect_timeout_s) as conn:
                send_msg(
                    conn, {"cmd": RELEASE, "daemon_generation": daemon_generation}
                )
                response = recv_msg(conn)
                if response.get("status") != "ok":
                    logger.warning("Weight cache daemon did not release the cache")
        except (WeightCacheUnavailableError, ConnectionError, OSError):
            logger.warning("Failed to ask the weight cache daemon to release")

    def _watch_daemon(self) -> threading.Thread | None:
        """Observe exactly the producer that exported this engine's weights."""
        conn = self._watch_socket
        if conn is None:
            raise CacheConfigMismatchError("Missing zero-copy owner connection")
        try:
            conn.settimeout(None)
            thread = threading.Thread(
                target=self._wait_for_daemon_exit,
                args=(conn, self._resolve_socket_path()),
                daemon=True,
                name="WeightCacheDaemonWatch",
            )
            thread.start()
        except Exception as error:
            # Already mapped. Losing the watch must not cause a disk fallback.
            conn.close()
            self.daemon_lost.set()
            logger.warning("Cache owner no longer watchable: %s", error)
            return None
        finally:
            self._watch_socket = None
        return thread
