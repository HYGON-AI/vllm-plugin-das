# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the native role, fallback, metadata and loading rules for ipc_cache."""
from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import math
import socket
import threading
from bisect import bisect_right
from collections import UserDict, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain
from typing import NamedTuple

import torch
from vllm.config import CacheConfig, KernelConfig, ModelConfig, ParallelConfig
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group, get_pp_group, get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size, model_parallel_is_initialized,
)
from vllm.logger import init_logger
from hcu_adapter.infra.native_namespace import bind_native
from vllm.model_executor.model_loader import utils as native
from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader
from vllm.preload import protocol as core_protocol
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    CacheConfigMismatchError, WeightCacheUnavailableError, hash_rope_parameters,
)

from .model import (
    local_tensors, packing_matches, prepare_ple, private_buffers, quant_method_id, restore_private_state,
    restore_mimo_references, rollback_model_on_error,
)
from .protocol import (
    DISK_FORMATS, GET_SOURCE, GET_STATE, RELEASE, UnsupportedWeightCacheModeError,
    PrimarySource, QuantLayout, model_identity, quant_config_hash, secondary_identity, secondary_sources,
    WeightCacheKey, WeightCacheState, attention_layout, bias_layout, changed_biases,
    close_entries, embedding_layout, hash_checkpoint, hash_engram_config, hash_ple_config,
    multimodal_layout, pp_layer_range, rotary_signature,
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


class _ReloadLayout(NamedTuple):
    """Resolved model geometry, independent of the loader and checkpoint."""
    attention_layout: str
    linear_biases: tuple
    tie_word_embeddings: tuple
    pp_layers: tuple | None
    pp_size: int
    pp_rank: int
    tp_size: int
    tp_rank: int
    dp_size: int
    dp_rank: int
    multimodal_layout: tuple | None
    skip_pp_tower: bool
    ple_config_hash: str | None
    engram_config_hash: str | None

    @classmethod
    def from_key(cls, key):
        return cls(*(getattr(key, name) for name in cls._fields))

    @classmethod
    def from_config(cls, config, runtime, *, standalone_key=None):
        mm = multimodal_layout(config)
        # Standalone callers may have a runtime without initialized groups
        # or vice versa. Only reuse fields that cannot be resolved live.
        if standalone_key is not None and not model_parallel_is_initialized():
            pp_size, pp_rank = standalone_key.pp_size, standalone_key.pp_rank
            tp_size, tp_rank = standalone_key.tp_size, standalone_key.tp_rank
            dp_size, dp_rank = standalone_key.dp_size, standalone_key.dp_rank
        else:
            pp = get_pp_group()
            pp_size, pp_rank = pp.world_size, pp.rank_in_group
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            # Across-DP PLE uses the joint DP x TP rank to select its rows.
            # Equal local tensor shapes do not imply equal vocabulary ranges.
            dp = get_dp_group()
            dp_size, dp_rank = dp.world_size, dp.rank_in_group
        if runtime is None and standalone_key is not None:
            skip_tower = standalone_key.skip_pp_tower
            engram = standalone_key.engram_config_hash
        else:
            skip_tower = bool(mm and pp_rank > 0 and uses_gpu_model_runner(runtime))
            engram = hash_engram_config(getattr(runtime, "engram_config", None))
        return cls(
            attention_layout(config), bias_layout(config), embedding_layout(config),
            pp_layer_range(config, pp_rank, pp_size), pp_size, pp_rank, tp_size, tp_rank,
            dp_size, dp_rank, mm, skip_tower, hash_ple_config(config), engram,
        )

    def check(self, other, *, operation="IPC reload"):
        for name in self._fields:
            if getattr(self, name) == getattr(other, name):
                continue
            if name == "linear_biases":
                name = changed_biases(self.linear_biases, other.linear_biases)
            elif name == "pp_layers":
                name = "PP layer range"
            elif name == "multimodal_layout":
                name = "Multimodal layout"
            elif name == "skip_pp_tower":
                name = "PP tower layout"
            raise CacheConfigMismatchError(f"{name} changed before {operation}")

    def check_resolved(self, config, runtime, rope, *, operation):
        self.check(self.from_config(config, runtime), operation=operation)
        if rope != hash_rope_parameters(config):
            raise CacheConfigMismatchError(f"RoPE parameters changed before {operation}")


def _remember_layout(model, layout, quant, rope):
    model._hcu_ipc_layout = layout
    model._hcu_ipc_quant_layout = quant
    model._hcu_ipc_rope_hash = rope


def check_worker_layout(model, runtime, config):
    # Core's iterator-based updates bypass IpcModelLoader.load_weights.
    layout = getattr(model, "_hcu_ipc_layout", None)
    if layout is None:
        raise CacheConfigMismatchError("Missing original model layout before weight update")
    layout.check_resolved(config, runtime, getattr(model, "_hcu_ipc_rope_hash", None),
                          operation="weight update")
    original = getattr(model, "_hcu_ipc_quant_layout", None)
    if (original != QuantLayout.from_config(config, runtime.kernel_config)
            or not packing_matches(model, config, processed=True)):
        raise CacheConfigMismatchError("quantization layout changed before weight update")


def _check_quant_layout(model, model_config, key):
    # Shapes and dtypes cannot distinguish packed rows such as MiniMax
    # split vs interleaved gate/up. A fresh loader only knows the new key.
    requested = QuantLayout.from_key(key)
    original = getattr(model, "_hcu_ipc_quant_layout", None)
    if original is None:
        if (key.quantization is not None or model_config.quantization is not None
                or hasattr(model, "_hcu_ipc_layout")):
            raise CacheConfigMismatchError("Missing target quantization layout for IPC reload")
    elif original != requested:
        raise CacheConfigMismatchError("Target quantization layout differs from IPC reload key")

    # Even for external models without a snapshot, a reused loader's key
    # must match the live settings. Standalone reload may lack a context.
    runtime = get_current_vllm_config_or_none()
    if runtime is not None:
        live = QuantLayout.from_config(model_config, runtime.kernel_config)
    else:
        live = requested._replace(
            quantization=model_config.quantization,
            quant_config_hash=quant_config_hash(model_config),
        )
    if live != requested or not packing_matches(model, model_config, processed=True):
        raise CacheConfigMismatchError("Active quantization layout changed during IPC reload")


def _writable_layout(tensor):
    if tensor.is_meta or tensor.layout != torch.strided:
        return False
    if not tensor.numel() or tensor.is_contiguous():
        return True
    # Allow transposes and ordinary sliced views. Each varying dimension
    # must span disjoint blocks of the lower-stride dimensions.
    axes = sorted((stride, size) for stride, size in zip(tensor.stride(), tensor.shape)
                  if size > 1)
    span = 1
    for stride, size in axes:
        if stride == 0:
            return False
        if stride < span:
            # Small interleaved views may still be disjoint. Bound the
            # fallback so checking a weight matrix never enumerates its rows.
            if tensor.numel() > 4096:
                return False
            offsets = {0}
            for step, count in axes:
                offsets = {base + i * step for base in offsets for i in range(count)}
            return len(offsets) == tensor.numel()
        span += (size - 1) * stride
    return True


class _ReloadRegion(NamedTuple):
    name: str
    write: bool
    start: int
    end: int
    width: int
    axes: tuple[tuple[int, int], ...]

    def blocks(self):
        starts = [self.start]
        for step, count in self.axes:
            starts = [p + i * step for p in starts for i in range(count)]
        return starts


def _record_region(regions, name, tensor, *, write):
    if not tensor.numel():
        return
    # Absolute byte addresses include the view offset and catch distinct
    # Storage wrappers over the same memory. Never compare across devices.
    start = tensor.data_ptr()
    item = width = tensor.element_size()
    axes = []
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size <= 1 or not stride:
            continue
        step = stride * item
        if step == width:
            width *= size
        else:
            axes.append((step, size))
    end = start + width + sum(step * (size - 1) for step, size in axes)
    regions[tensor.device].append(_ReloadRegion(name, write, start, end, width, tuple(axes)))


def _overlapping_regions(left, right):
    # The enclosing ranges already intersect. Strided blocks with disjoint
    # residues (e.g. even/odd columns) cannot touch, even in large matrices.
    if left.start == right.start or not (left.axes or right.axes):
        return True
    period = math.gcd(*(step for step, _ in left.axes + right.axes))
    delta = (right.start - left.start) % period
    if left.width <= delta <= period - right.width:
        return False
    # Check irregular views exactly when the number of contiguous blocks
    # is bounded. Refuse ambiguous large views before writing any tensor.
    if any(math.prod(n for _, n in view.axes) > 4096 for view in (left, right)):
        return True
    starts = sorted(left.blocks())
    for p in right.blocks():
        i = bisect_right(starts, p - left.width)
        if i < len(starts) and starts[i] < p + right.width:
            return True
    return False


def _disjoint_columns(group):
    # Sorted first blocks occupy separate columns within one shared
    # period. All further blocks shift by whole periods, even for mixed
    # strides. Otherwise leave the decision to the pairwise check.
    end = group[0].start
    period = 0
    for view in group:
        if view.start < end:
            return False
        end = view.start + view.width
        for step, _ in view.axes:
            period = math.gcd(period, step)
    return end - group[0].start <= period


def _check_reload_regions(regions):
    for views in regions.values():
        ordered = sorted(views, key=lambda v: v.start)
        # Isolate connected ranges so independent weights do not prevent
        # the linear check for a large set of interleaved views.
        first = 0
        while first < len(ordered):
            stop = first + 1
            end = ordered[first].end
            while stop < len(ordered) and ordered[stop].start < end:
                end = max(end, ordered[stop].end)
                stop += 1
            if stop > first + 1:
                group = ordered[first:stop]
                if not _disjoint_columns(group):
                    _check_region_pairs(group)
            first = stop


def _check_region_pairs(group):
    active = []
    for view in group:
        active = [prev for prev in active if prev.end > view.start]
        for prev in active:
            if (view.write or prev.write) and _overlapping_regions(prev, view):
                raise CacheConfigMismatchError(
                    f"IPC reload storage overlap between {prev.name} and {view.name}"
                )
        active.append(view)


def _glm_mla_layouts(model, model_config):
    if getattr(model_config, "quantization", None) != "hcu_glm5next_pd_channel_fp8":
        return
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    owners = {}
    for prefix, layer in model.named_modules(remove_duplicate=False):
        if (type(layer) is not MLAAttention or layer.kv_lora_rank != 512
                or layer.is_aiter_triton_fp4_bmm_enabled
                or layer.is_aiter_triton_fp8_bmm_enabled or layer.dcp_q_replicate):
            continue
        # Core splits kv_b_proj into [L,N,P] and [L,N,V] after loading.
        heads = layer.num_heads
        owner = owners.setdefault(id(layer), prefix)
        yield prefix + ".W_UV", owner + ".W_UV", ("param", (heads, 512, layer.v_head_dim), model_config.dtype)
        yield prefix + ".W_UK_T", owner + ".W_UK_T", ("param", (heads, layer.qk_nope_head_dim, 512), model_config.dtype)


def _check_tensor_layout(model, state, *, initial, model_config=None):
    """Preflight the entire local shard before Core registers or copies anything."""
    entries, aliases = state.entries, state.aliases
    expected = {}
    canonical = {}
    for name, module, tensor, layout in local_tensors(model):
        if not initial and not _writable_layout(tensor):
            raise CacheConfigMismatchError(f"Unwritable IPC reload target {name}")
        expected[name] = layout
        # Initial mapping can re-tie checkpoint weights, but it must not
        # split one target across two sources. Reload uses deduplicated names.
        source = aliases.get(name, name)
        if canonical.setdefault(id(tensor), source if initial else name) != source:
            raise CacheConfigMismatchError(f"IPC alias mismatch for {name}")

    if initial:
        for name, owner, layout in _glm_mla_layouts(model, model_config):
            if aliases.get(name, name) != owner or name in state.quant_changes:
                raise CacheConfigMismatchError(f"Invalid derived MLA tensor {name}")
            expected.setdefault(name, layout)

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
    _check_tensor_layout(model, state, initial=initial, model_config=model_config)


class IpcModelLoader(IpcWeightCacheLoader):
    """Strict opt-in only. Native ipc_cache keeps Core's storage manifest."""

    def __init__(self, load_config):
        options = dict(load_config.model_loader_extra_config or {})
        self.mode = options.pop("mode", "zero_copy")
        if self.mode not in ("zero_copy", "copy"):
            raise ValueError(f"Invalid weight cache mode {self.mode!r}")
        super().__init__(replace(load_config, model_loader_extra_config=options))
        self.daemon_lost = threading.Event()
        self._cache_key = None

    def get_external_weight_memory(self, vllm_config):
        if self.mode == "copy":
            return 0
        return super().get_external_weight_memory(vllm_config)

    def _request_state_with_startup_wait(self, cache_key, *, is_reload=False):
        return self._with_startup_wait(lambda: self._request_state(cache_key, is_reload=is_reload))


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
        with rollback_model_on_error(vllm_config, model_config):
            quant = QuantLayout.from_config(model_config, vllm_config.kernel_config)
            layout = _ReloadLayout.from_config(model_config, vllm_config)
            model = super()._fallback_load(vllm_config, model_config, prefix)
            if isinstance(model, torch.nn.Module):
                # Constructors can resolve draft layer types and RoPE in place.
                # Never borrow the rejected daemon's key for this disk model.
                resolved = _ReloadLayout.from_config(model_config, vllm_config)
                if self.is_draft:
                    layout = layout._replace(attention_layout=resolved.attention_layout)
                layout.check(resolved, operation="disk load completion")
                if (quant != QuantLayout.from_config(model_config, vllm_config.kernel_config)
                        or not packing_matches(model, model_config, processed=True)):
                    raise CacheConfigMismatchError("quantization layout changed during disk load")
                _remember_layout(model, resolved, quant, hash_rope_parameters(model_config))
            return model

    def load_model(self, vllm_config, model_config, prefix=""):
        self._cache_key = None
        self._disk_format = "auto"
        self._config = vllm_config
        self._generation = None
        try:
            core_protocol.check_weight_cache_loader_support(
                vllm_config, model_config, is_draft=self.is_draft)
            try:
                state = self._fetch_entries(model_config, vllm_config.cache_config,
                                            vllm_config.parallel_config, vllm_config.kernel_config)
                return self._build_model(vllm_config, model_config, prefix, state)
            except core_protocol.UnsupportedQuantForIPCError:
                raise
            except (CacheConfigMismatchError, WeightCacheUnavailableError, OSError, RuntimeError):
                if not self.fallback:
                    raise
                logger.warning("Strict weight cache unavailable, loading from disk", exc_info=True)
            return self._fallback_load(vllm_config, model_config, prefix)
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
        release = False
        try:
            with rollback_model_on_error(vllm_config, model_config), _isolated_rope_cache():
                self._check_lookup(model_config, self._cache_key)
                prepare_ple(vllm_config, model_config)
                self._check_mapping_quantization()
                # Run the native meta constructor, post-processing and materialization.
                # Validate the live module layout before opening any IPC handle.
                def install(model, tensors, manifest, aliases):
                    _, device_index = native._load_device(self.load_config, vllm_config)
                    self._apply_entries(model, state, device_index)

                build = bind_native(native.build_model_from_processed_weights,
                                    {"_register_processed_tensors": install})
                model = build(vllm_config, model_config, prefix, {}, {}, state.aliases,
                              state.attrs, self.load_config)
                # Core has now run quantizer postprocessing and materialized
                # remaining buffers. Only a validated model may own the watch
                # socket or acknowledge a successful copy to the daemon.
                self._check_mapping_quantization(model, processed=True)
                key = self._cache_key
                layout = _ReloadLayout.from_key(key)
                layout.check_resolved(model_config, vllm_config, state.loaded_rope_hash,
                                      operation="IPC mapping completion")
                _remember_layout(model, layout, QuantLayout.from_key(key), state.loaded_rope_hash)
                self._mapping_config = None
                if self.mode == "zero_copy":
                    model._hcu_ipc_generation = self._generation
                    self._watch_daemon()
                else:
                    release = True
                return model
        except CacheConfigMismatchError:
            # Return pending references before asking the daemon to free
            # its model. Native Core handles other copy-mode failures.
            release = self.fallback and self.mode == "copy"
            raise
        finally:
            self._mapping_config = None
            close_entries(state.entries)
            if release:
                self._send_release()
            if self._watch_socket is not None:
                self._watch_socket.close()
                self._watch_socket = None

    def load_weights(self, model, model_config):
        # A reload may use a fresh loader. Never copy a replacement daemon's
        # tensors into the old daemon's shared allocation.
        if self._cache_key is not None:
            # Core caches the pre-construction config, but the backing files
            # can be replaced between load_model and an in-place reload.
            self._check_sources(model, model_config, self._cache_key)
        self._generation = getattr(model, "_hcu_ipc_generation", None)
        self._reload_target = (model, model_config)
        original_key = self._cache_key
        try:
            self._reload_weights(model, model_config)
        except BaseException:
            self._cache_key = original_key
            raise
        finally:
            self._generation = None
            self._reload_target = None
            if self._reload_entries is not None:
                close_entries(self._reload_entries)
                self._reload_entries = None

    def _reload_weights(self, model, model_config):
        # Core streams rebuild/copy pairs. Stage the mappings (not clones)
        # so an import failure cannot leave a partially refreshed model.
        device_index = torch.accelerator.current_device_index()
        if self._cache_key is None:
            runtime = get_current_vllm_config()
            state = self._fetch_entries(
                model_config, runtime.cache_config, runtime.parallel_config,
                runtime.kernel_config, is_reload=True,
            )
        else:
            state = self._state_for_key(self._cache_key, is_reload=True)
        targets = dict(model.named_parameters(remove_duplicate=False))
        targets.update(model.named_buffers(remove_duplicate=False))
        staged = []
        regions = defaultdict(list)
        try:
            for name, entry in state.entries.items():
                target = targets[name]
                source = entry.rebuild(device_index)
                if (source.is_meta or source.layout != torch.strided
                        or source.shape != target.shape or source.dtype != target.dtype):
                    raise CacheConfigMismatchError(f"Invalid IPC reload source {name}")
                # Entries contain only canonical names, so tied weights
                # participate once. A zero-copy no-op still needs protection
                # against a write through another view.
                same = (target.device == source.device
                        and target.data_ptr() == source.data_ptr()
                        and target.stride() == source.stride()
                        and target.is_conj() == source.is_conj()
                        and target.is_neg() == source.is_neg())
                _record_region(regions, name, target, write=not same)
                if not same:
                    _record_region(regions, name, source, write=False)
                    staged.append((target, source))
            _check_reload_regions(regions)
            # A slow device import can outlive the selected checkpoint.
            self._check_sources(model, model_config, self._cache_key)
            _check_quant_layout(model, model_config, self._cache_key)
            if hash_rope_parameters(model_config) != state.loaded_rope_hash:
                raise CacheConfigMismatchError("RoPE parameters changed during IPC reload")
            with torch.inference_mode():
                for target, source in staged:
                    # Match Core's inference-only reload. A regular copy_
                    # bumps ordinary parameters' versions even in inference
                    # mode, invalidating AITER's prepared storage snapshots.
                    target.data.copy_(source)
        finally:
            # A retained exception traceback must not pin the opened sources.
            source = None
            staged.clear()

    def _state_for_key(self, cache_key, *, is_reload=False):
        target = self._reload_target if is_reload else None
        if target is not None:
            # A new loader may be paired with a model built under an older split.
            model, model_config = target
            _check_quant_layout(model, model_config, cache_key)
            layout = getattr(model, "_hcu_ipc_layout", None)
            if layout is not None:
                layout.check(cache_key)
            elif cache_key.ple_config_hash is not None:
                raise CacheConfigMismatchError("Missing original PLE layout before IPC reload")
            elif hasattr(model, "_hcu_ipc_quant_layout"):
                raise CacheConfigMismatchError("Missing original model layout before IPC reload")
        request = self._request_state if self.fallback else self._request_state_with_startup_wait
        state = request(cache_key, is_reload=is_reload)
        # Validate outside the startup retry loop and before any copy_.
        if target is not None:
            self._check_sources(model, model_config, cache_key)
            _preflight(model, state, model_config, initial=False)
        return state

    def _check_lookup(self, model_config, key):
        runtime = self._config or get_current_vllm_config_or_none()
        if changed := key.lookup_mismatch(model_config, runtime):
            raise CacheConfigMismatchError(f"{changed} changed before IPC mapping or reload")

    def _check_sources(self, model, model_config, key):
        # Use one field set before the request, after receiving entries and
        # after the last rebuild. No weight has been written at these points.
        runtime = self._config or get_current_vllm_config_or_none()
        live = _ReloadLayout.from_config(model_config, runtime, standalone_key=key)
        _ReloadLayout.from_key(key).check(live, operation="IPC mapping or reload")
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

    def _check_mapping_quantization(self, model=None, *, processed=False):
        actual = QuantLayout.from_config(self._mapping_config, self._config.kernel_config)
        if actual != QuantLayout.from_key(self._cache_key):
            raise CacheConfigMismatchError("IPC quantization layout changed during mapping")
        if model is not None and not packing_matches(model, self._mapping_config, processed=processed):
            raise CacheConfigMismatchError("IPC quantization packing differs during mapping")

    def _apply_entries(self, model, state, device_index):
        if self._mapping_config is not None and self._cache_key is not None:
            self._check_mapping_quantization(model)
            if self._cache_key.is_draft:
                if not state.loaded_attention_layout:
                    raise CacheConfigMismatchError("Missing resolved draft attention_layout")
                self._cache_key = replace(
                    self._cache_key, attention_layout=state.loaded_attention_layout,
                )
            self._check_sources(model, self._mapping_config, self._cache_key)
            _preflight(model, state, self._mapping_config, initial=True)
        tensors = {}
        descriptions = {}
        for name, entry in state.entries.items():
            value = entry.rebuild(device_index)
            tensors[name] = value.clone() if self.mode == "copy" else value
            descriptions[name] = {"is_param": entry.kind == "param"}
        native._register_processed_tensors(model, tensors, {"tensors": descriptions}, state.aliases)
        if getattr(self._mapping_config, "quantization", None) == "mimo-v2-flash-channel-int8-ipc":
            restore_mimo_references(model)
        if self._mapping_config is not None and self._cache_key is not None:
            self._check_mapping_quantization(model)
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
            indexer_kv_dtype=runtime.attention_config.indexer_kv_dtype,
            engram_cpu_offload=bool(runtime.engram_config and runtime.engram_config.cpu_offload),
            engram_dp_shared_memory=bool(runtime.engram_config and runtime.engram_config.dp_shared_memory),
            engram_embedding_across_dp=bool(runtime.engram_config and runtime.engram_config.embedding_across_dp),
            load_format=disk_format,
            sources=sources,
            primary=primary,
            engram_config=runtime.engram_config,
            use_v2_model_runner=uses_gpu_model_runner(runtime),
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
            entries = response.get("entries", {})
            try:
                generation = response.get("daemon_generation")
                if not isinstance(generation, str) or not generation:
                    raise CacheConfigMismatchError(
                        "Weight cache daemon did not identify the exported generation"
                    )
                if is_reload and self._generation is not None and generation != self._generation:
                    raise CacheConfigMismatchError("IPC reload changed daemon generation")
                self._check_gpu_uuid(response.get("gpu_uuid"))
                if "entries" not in response:
                    raise CacheConfigMismatchError("Missing IPC tensor entries")
                if self.mode == "copy" and any(
                    entry.host_weight is not None for entry in entries.values()
                ):
                    raise UnsupportedWeightCacheModeError(
                        "Pinned host weights require zero_copy IPC mode"
                    )
                for tensor in entries.values():
                    if tensor.host_weight is not None:
                        tensor.host_weight.receive(conn)
                watch = conn.dup() if self.mode == "zero_copy" and not is_reload else None
            except BaseException:
                close_entries(entries)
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
        # Core calls this inside _build_model, before our final preflight.
        if self._mapping_config is not None:
            return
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

    def _wait_for_daemon_exit(self, conn, socket_path):
        try:
            super()._wait_for_daemon_exit(conn, socket_path)
        finally:
            self.daemon_lost.set()

    def _watch_daemon(self) -> threading.Thread | None:
        """Observe exactly the producer that exported this engine's weights."""
        # Keep the socket local until _build_model accepts the model.
        if self._mapping_config is not None:
            return None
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
