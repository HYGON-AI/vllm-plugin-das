# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Additional identity and descriptor fields for the HCU IPC pair."""
import json
import logging
import os
import socket
import struct
from copy import copy
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME
from vllm.config import LoadConfig, ModelConfig
from vllm.config.utils import normalize_value
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.model_loader.weight_cache import protocol as native
from vllm.model_executor.model_loader.weight_cache.protocol import CacheConfigMismatchError
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.utils.hashing import safe_hash

from .host_weights import HostWeightHandle, get_host_weight_handle


# Native 0.33 ignores unknown fields on its release command.
# A replacement native daemon must reject the command itself, even on the
# same socket. Keep get_memory native for Core's draft accounting.
# Older producers ignore unknown key fields, including layer routing.
GET_SOURCE = "hcu_get_source_v3"
GET_STATE = "hcu_get_state_v12"
RELEASE = "hcu_release_v1"


class UnsupportedWeightCacheModeError(native.UnsupportedQuantForIPCError):
    """Permanent error. The native loader must never release a shared host table."""


def hash_engram_config(engram_config) -> str | None:
    return engram_config.compute_hash() if engram_config else None


def hash_ple_config(model_config: ModelConfig) -> str | None:
    """Identify the effective Qwen4Exp PLE table and row layout."""
    text_config = getattr(model_config, "hf_text_config", None)
    if not getattr(text_config, "ple_layer_ids", None):
        return None
    fields = (
        "ple_layer_ids",
        "ple_embed_dim",
        "ple_embedding_dtype",
        "ple_conv_kernel_size",
        "ngram_size",
        "heads_per_ngram",
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "vocab_size",
        "eos_token_id",
    )
    layout = {name: getattr(text_config, name, None) for name in fields}
    layout["seed"] = getattr(text_config, "seed", 1234)
    layout["split_ngram_parts"] = getattr(text_config, "split_ngram_parts", 512)
    payload = json.dumps(normalize_value(layout), sort_keys=True)
    return safe_hash(payload.encode(), usedforsecurity=False).hexdigest()


def _checkpoint_file_identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _safetensors_shard_identity(path: str) -> tuple[tuple[int, ...], bytes]:
    """Read the identity and header of the same opened checkpoint shard."""
    with open(path, "rb") as f:
        identity = _checkpoint_file_identity(os.fstat(f.fileno()))
        size_bytes = f.read(8)
        if len(size_bytes) != 8:
            raise CacheConfigMismatchError(f"Invalid safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", size_bytes)
        if header_len > identity[2] - len(size_bytes):
            raise CacheConfigMismatchError(f"Invalid safetensors header in {path}")
        header = f.read(header_len)
        if (
            len(header) != header_len
            or identity != _checkpoint_file_identity(os.fstat(f.fileno()))
            or identity != _checkpoint_file_identity(os.stat(path))
        ):
            raise CacheConfigMismatchError(f"Checkpoint shard changed: {path}")
        return identity, size_bytes + header


def _index_identity(path):
    try:
        return _checkpoint_file_identity(os.stat(path))
    except FileNotFoundError:
        return None


DISK_FORMATS = frozenset({
    "auto", "hf", "pt", "mistral", "safetensors", "fastsafetensors", "instanttensor",
})


def model_identity(config, is_draft: bool) -> str:
    """Identify the requested model independently of replaceable weight files."""
    root = os.fspath(config.model)
    if os.path.isdir(root):
        st = os.stat(root)
        root = (st.st_dev, st.st_ino)
    hf = getattr(config, "hf_config", None)
    identity = (
        root, getattr(hf, "architectures", None), getattr(hf, "model_type", None),
        getattr(config, "revision", None), is_draft,
    )
    return safe_hash(json.dumps(identity).encode(), usedforsecurity=False).hexdigest()


@dataclass(frozen=True)
class PrimarySource:
    """Match DefaultModelLoader.get_all_weights on the constructed model."""

    fall_back_to_pt: bool = True
    patterns: tuple[str, ...] | None = None

    @classmethod
    def from_model(cls, model):
        patterns = getattr(model, "allow_patterns_overrides", None)
        if patterns is not None and iter(patterns) is patterns:
            raise CacheConfigMismatchError("Strict IPC requires repeatable primary patterns")
        return cls(
            getattr(model, "fall_back_to_pt_during_load", True),
            tuple(patterns) if patterns is not None else None,
        )


@dataclass(frozen=True)
class SecondarySource:
    """Core Source options relative to the engine's own checkpoint root."""

    subfolder: str | None
    prefix: str
    revision: str | None
    fall_back_to_pt: bool
    patterns: tuple[str, ...] | None


def secondary_sources(model, root: str) -> tuple[SecondarySource, ...]:
    sources = []
    declared = getattr(model, "secondary_weights", ())
    if iter(declared) is declared:
        raise CacheConfigMismatchError("Strict IPC requires repeatable secondary weights")
    for source in declared:
        if os.path.realpath(source.model_or_path) != os.path.realpath(root):
            raise CacheConfigMismatchError("External secondary weights require disk loading")
        patterns = source.allow_patterns_overrides
        sources.append(SecondarySource(
            source.subfolder, source.prefix, source.revision, source.fall_back_to_pt,
            tuple(patterns) if patterns is not None else None,
        ))
    return tuple(sources)


def hash_checkpoint(
    model: str, load_format: str = "auto", revision=None, *,
    source: PrimarySource | SecondarySource = PrimarySource(),
):
    """Fingerprint local shards selected by Core for one weight source."""
    if load_format not in DISK_FORMATS:
        raise CacheConfigMismatchError(f"Unsupported strict IPC disk format: {load_format}")
    if not os.path.isdir(model):
        return None

    secondary = isinstance(source, SecondarySource)
    subfolder = source.subfolder if secondary else None
    patterns = source.patterns
    folder = os.path.join(model, subfolder) if subfolder else model
    # Only accept local, relative selectors. The daemon cannot choose a
    # different root or ask the consumer to open an arbitrary absolute path.
    for part in (subfolder or ".", *(patterns or ())):
        if os.path.isabs(part) or ".." in part.split(os.sep):
            raise CacheConfigMismatchError("Invalid primary or secondary weight selector")
    if secondary and any(os.path.dirname(pattern) for pattern in patterns or ()):
        raise CacheConfigMismatchError("Use subfolder for secondary weight directories")
    root = os.path.realpath(model)
    if subfolder and os.path.commonpath([os.path.realpath(folder), root]) != root:
        raise CacheConfigMismatchError("Secondary folder outside the checkpoint")

    # The Core repo listing can be cached. Repeating its format rules using
    # a fresh glob can select different files when a directory is updated.
    indices = {} if load_format == "pt" or patterns is not None else {
        name: _index_identity(os.path.join(folder, name))
        for name in (SAFE_WEIGHTS_INDEX_NAME, "consolidated.safetensors.index.json")
    }
    loader = DefaultModelLoader(LoadConfig(load_format=load_format))
    try:
        _, files, safetensors, index_name = loader._prepare_weights(
            model_name_or_path=model, subfolder=subfolder, revision=revision,
            fall_back_to_pt=source.fall_back_to_pt,
            allow_patterns_overrides=list(patterns) if patterns is not None else None,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise CacheConfigMismatchError(
            f"No {load_format} checkpoint could be resolved in {model}: {exc}"
        ) from exc
    hasher = safe_hash(b"checkpoint-file-identity-v1", usedforsecurity=False)
    for path in sorted(files):
        if patterns and os.path.commonpath(
            [root, os.path.realpath(os.path.dirname(path))]
        ) != root:
            raise CacheConfigMismatchError("Selected weights outside the checkpoint")
        if safetensors:
            identity, header = _safetensors_shard_identity(path)
        else:
            # Never deserialize a torch pickle to identify its backing file.
            identity, header = _checkpoint_file_identity(os.stat(path)), b""
        hasher.update(json.dumps((os.path.relpath(path, folder), identity)).encode())
        hasher.update(header)
    if safetensors and patterns is None:
        index_path = os.path.join(folder, index_name)
        index_identity = indices[index_name]
        if index_identity != _index_identity(index_path):
            raise CacheConfigMismatchError(f"Checkpoint index changed: {index_path}")
        if index_identity is not None:
            hasher.update(json.dumps(index_identity).encode())
    return hasher.hexdigest()


def secondary_identity(root, load_format, sources):
    result = []
    for source in sources:
        if not isinstance(source, SecondarySource):
            raise CacheConfigMismatchError("Invalid secondary weight descriptor")
        digest = hash_checkpoint(root, load_format, source.revision, source=source)
        if digest is None:
            raise CacheConfigMismatchError("Secondary weights require a local checkpoint")
        result.append((source, digest))
    return tuple(result)


def config_scopes(config):
    hf = getattr(config, "hf_config", None)

    def nested(name):
        return hf.get(name) if isinstance(hf, dict) else getattr(hf, name, None)

    return (
        ("model", hf),
        ("text", getattr(config, "hf_text_config", None)),
        ("nested", nested("text_config")),
        ("vision", nested("vision_config")),
    )


def attention_layout(config) -> str:
    """Equal packed QKV widths do not imply equal head or rotary layouts."""
    fields = (
        "vocab_size", "padded_vocab_size", "draft_vocab_size", "num_position_embeddings",
        "image_size", "patch_size", "temporal_patch_size", "spatial_merge_size",
        "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
        "num_heads", "num_kv_heads", "n_head", "n_head_kv", "n_embd", "head_size",
        "encoder_attention_heads", "decoder_attention_heads", "num_query_heads",
        "n_heads", "n_kv_heads", "kv_n_heads", "heads", "attention_head_dim",
        "swa_num_attention_heads", "swa_num_key_value_heads", "swa_head_dim",
        "num_query_groups", "rope_head_dim", "rotary_emb_base",
        "multi_query", "multi_query_group_num", "qk_head_dim", "qk_nope_head_dim",
        "qk_rope_head_dim", "v_head_dim", "kv_channels", "kv_lora_rank", "q_lora_rank",
        "rope_dim", "rotary_dim", "rotary_pct", "partial_rotary_factor",
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "global_head_dim", "num_global_key_value_heads",
        "dual_chunk_attention_config", "max_position_embeddings", "mrope_positions_factor",
        "rotary_emb_interleaved", "rope_local_theta", "layer_rope_theta", "no_rope_layers",
        "partial_rotary_factors", "rotary_emb_dim", "attn_rotary_emb",
        # Order is significant even when all projection and table sizes match.
        "layer_types", "mlp_layer_types", "mtp_layer_types", "mtp_mlp_layer_types",
        "hybrid_layer_pattern", "hybrid_layer_ids", "hybrid_override_pattern",
        "mtp_hybrid_override_pattern", "full_attention_interval", "attention_type",
        "sliding_window", "sliding_windows", "sliding_window_size", "sliding_window_pattern",
        "interleaved_sliding_window", "mtp_sliding_windows", "qk_normalization",
        "use_qk_norm", "qk_norm", "use_head_wise_attn_gate",
    )
    layout = {}
    get_vocab_size = getattr(config, "get_vocab_size", None)
    if get_vocab_size is not None:
        layout["effective_vocab_size"] = get_vocab_size()
    for scope, cfg in config_scopes(config):
        if cfg is None:
            continue
        values = {}
        # Qwen3NextAttention doubles Q width by default. Omit that default
        # from the fingerprint so missing and explicit True are equivalent.
        gate = (cfg.get("attn_output_gate", True) if isinstance(cfg, dict)
                else getattr(cfg, "attn_output_gate", True))
        if gate is not True:
            values["attn_output_gate"] = gate
        # Core hashes text rope_parameters (including rotary dimensions)
        # separately because constructors can normalize them in place.
        names = fields + ("rope_parameters",) if scope == "vision" else fields
        for name in names:
            value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
            if value is not None:
                values[name] = value
        # Older configs expose these directly. Avoid compatibility properties
        # synthesized from the mutable text rope_parameters dictionary.
        attrs = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", {})
        for name in ("rope_theta", "rope_scaling", "rotary_kwargs"):
            if attrs.get(name) is not None:
                values[name] = attrs[name]
        if values:
            layout[scope] = values
    payload = json.dumps(normalize_value(layout), sort_keys=True)
    return safe_hash(payload.encode(), usedforsecurity=False).hexdigest()


def bias_layout(config) -> tuple[tuple[str, str, bool | None], ...]:
    """Capture resolved switches, distinguishing missing, None and False."""
    # Include aliases/properties as well as model-specific instance flags.
    switches = {
        "bias", "use_bias", "add_bias", "enable_bias", "linear_bias",
        "attention_bias", "attn_bias", "qkv_bias", "use_qkv_bias", "add_qkv_bias",
        "qkv_proj_bias", "projection_bias", "mlp_bias", "mlp_fc1_bias", "mlp_fc2_bias",
    }
    missing = object()
    result = []
    for scope, cfg in config_scopes(config):
        fields = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", {})
        names = switches.union(k for k in fields if isinstance(k, str) and k.endswith("_bias"))
        for name in sorted(names):
            value = cfg.get(name, missing) if isinstance(cfg, dict) else getattr(cfg, name, missing)
            if value is None or isinstance(value, (bool, int, float, str)):
                result.append((scope, name, None if value is None else bool(value)))
    return tuple(result)


def changed_biases(left, right):
    return sorted({name for _, name, _ in set(left).symmetric_difference(right)})


def embedding_layout(config):
    """Use the resolved flags, after Core's checkpoint-based untying."""
    hf = getattr(config, "hf_config", None)
    text = getattr(config, "hf_text_config", None)
    nested = getattr(hf, "text_config", None)
    return (
        getattr(hf, "tie_word_embeddings", None),
        getattr(text, "tie_word_embeddings", None),
        getattr(nested, "tie_word_embeddings", None),
        getattr(config, "word_embeddings_untied_by_checkpoint", False),
    )


def constructed_embedding_layout(config):
    """Predict the Qwen3-VL-MoE container's forwarding before construction.

    Keep the request key unmodified. Transformers supplies True for an omitted
    text flag, but Core and the guarded container forward the parent's False.
    Never normalize the live flags during validation or in-place reload.
    """
    layout = embedding_layout(config)
    hf = getattr(config, "hf_config", None)
    text = getattr(config, "hf_text_config", None)
    if (layout[0] is False and layout[1] is True and layout[2] is True
            and layout[3] is False
            and getattr(hf, "model_type", None) == "qwen3_vl_moe"
            and getattr(hf, "architectures", None) == ["Qwen3VLMoeForConditionalGeneration"]
            and getattr(text, "model_type", None) == "qwen3_vl_moe_text"
            and text is getattr(hf, "text_config", None)):
        return (False, False, False, False)
    return layout


def pp_layer_range(
    model_config: ModelConfig, pp_rank: int, pp_size: int,
) -> tuple[int, int, int] | None:
    """Use the same half-open interval as Core make_layers, including custom splits."""
    get_total = getattr(model_config, "get_total_num_hidden_layers", None)
    total = get_total() if get_total is not None else getattr(
        getattr(model_config, "hf_text_config", None), "num_hidden_layers", None
    )
    if total is None:
        if pp_size > 1:
            raise CacheConfigMismatchError("Missing layer count for strict PP cache")
        return None
    if pp_size == 1:
        return (total, 0, total)
    start, end = get_pp_indices(total, pp_rank, pp_size)
    if not 0 <= start <= end <= total:
        raise CacheConfigMismatchError("Invalid PP layer range")
    return (total, start, end)


def multimodal_layout(model_config: ModelConfig) -> tuple | None:
    """Match Core's tower/LM construction and encoder sharding decisions."""
    mm = getattr(model_config, "multimodal_config", None)
    if mm is None:
        return None
    # Positive limits affect request capacity, not the weights. Track zero
    # limits for all modalities, including paired image/video vision towers.
    disabled = tuple(sorted(
        modality for modality in mm.limit_per_prompt
        if mm.get_limit_per_prompt(modality) == 0
    ))
    normalize = bool(mm.mm_device_do_normalize)
    norm = None
    if normalize and not mm.language_model_only:
        # Use the same processor precedence and flag folding as build_mm_input_norm.
        # Both identity and affine layouts can occur with normalization enabled.
        from vllm.model_executor.layers.fusion.mm_input_norm import _load_norm_params

        params = _load_norm_params(model_config)
        norm = (tuple(params.image_mean), tuple(params.image_std), params.rescale_factor)
    return (mm.language_model_only, mm.mm_encoder_only, mm.mm_encoder_tp_mode,
            disabled, normalize, norm)


def defer_checkpoint(model_config):
    """Let Core compute non-file fields without probing unselected shards."""
    # The native key always hashes root safetensors for a local path. Use
    # its non-directory branch until DefaultModelLoader selects the files.
    view = copy(model_config)
    view.model = ""
    return view


def _quant_config(model_config):
    # Match get_quant_config in vLLM 0.33, including the CT fallbacks.
    hf = model_config.hf_config
    quant = getattr(hf, "quantization_config", None)
    if quant is None:
        quant = getattr(getattr(hf, "text_config", None), "quantization_config", None)
    if quant is None:
        quant = getattr(hf, "compression_config", None)
    return quant


def quant_config_hash(model_config):
    return native._hash_quant_config(
        quant_config=_quant_config(model_config),
        runtime_quant_config=model_config.quantization_config,
    )


class QuantLayout(NamedTuple):
    """Immutable packing identity, independent of the checkpoint path."""
    quantization: str | None
    quant_config_hash: str
    moe_backend: str
    linear_backend: str
    linear_backend_per_quant: tuple[tuple[str, str], ...]

    @classmethod
    def from_config(cls, model_config, kernel):
        return cls(
            model_config.quantization, quant_config_hash(model_config),
            kernel.moe_backend, kernel.linear_backend,
            tuple(sorted((kernel.linear_backend_per_quant or {}).items())),
        )

    @classmethod
    def from_key(cls, key):
        return cls(key.quantization, key.quant_config_hash, key.moe_backend,
                   key.linear_backend, key.linear_backend_per_quant)


@dataclass(frozen=True)
class WeightCacheKey(native.WeightCacheKey):
    engram_config_hash: str | None = None
    ple_config_hash: str | None = None
    multimodal_layout: tuple | None = None
    attention_layout: str = ""
    linear_biases: tuple[tuple[str, str, bool | None], ...] = ()
    tie_word_embeddings: tuple[bool | None, bool | None, bool | None, bool] = (
        None, None, None, False,
    )
    pp_layers: tuple[int, int, int] | None = None
    skip_pp_tower: bool = False
    load_format: str = "auto"
    model_id: str = ""
    primary: PrimarySource = PrimarySource()
    secondary_weights: tuple[tuple[SecondarySource, str], ...] = ()

    def lookup_mismatch(self, model_config, runtime) -> str | None:
        # EOS is a Python attribute while the hash multipliers are buffers.
        # Tensor shape and dtype checks cannot establish lookup compatibility.
        if hash_ple_config(model_config) != self.ple_config_hash:
            return "ple_config_hash"
        # Standalone reload can run outside a VllmConfig context.
        if runtime is not None:
            engram = getattr(runtime, "engram_config", None)
            if hash_engram_config(engram) != self.engram_config_hash:
                return "engram_config_hash"
        return None

    @classmethod
    def extend(
        cls, key, model_config, engram_config, *, load_format="auto",
        use_v2_model_runner=False, sources=(), primary=PrimarySource(),
    ):
        fields = vars(key).copy()
        # Core already fingerprints a top-level scheme.
        if (getattr(model_config.hf_config, "quantization_config", None) is None
                and _quant_config(model_config) is not None):
            fields["quant_config_hash"] = quant_config_hash(model_config)
        # The daemon only knows primary selectors once create_model returns.
        if primary is not None:
            fields["checkpoint"] = (
                hash_checkpoint(model_config.model, load_format, key.revision, source=primary)
                or model_config.model
            )
        layout = multimodal_layout(model_config)
        return cls(
            **fields,
            engram_config_hash=hash_engram_config(engram_config),
            ple_config_hash=hash_ple_config(model_config),
            multimodal_layout=layout,
            attention_layout=attention_layout(model_config),
            linear_biases=bias_layout(model_config),
            tie_word_embeddings=embedding_layout(model_config),
            pp_layers=pp_layer_range(model_config, key.pp_rank, key.pp_size),
            skip_pp_tower=bool(layout and key.pp_rank > 0 and use_v2_model_runner),
            load_format=load_format,
            model_id=model_identity(model_config, key.is_draft),
            primary=primary if primary is not None else PrimarySource(),
            secondary_weights=secondary_identity(model_config.model, load_format, sources),
        )

    @classmethod
    def from_model_config(
        cls, model_config, *args, engram_config=None, load_format="auto",
        use_v2_model_runner=False, sources=(), primary=PrimarySource(), **kwargs,
    ):
        key = native.WeightCacheKey.from_model_config(
            defer_checkpoint(model_config), *args, **kwargs
        )
        return cls.extend(
            key, model_config, engram_config, load_format=load_format,
            use_v2_model_runner=use_v2_model_runner, sources=sources, primary=primary,
        )


def rotary_signature(module) -> tuple:
    """Identify the actual table selected by a layer, without reading device data."""
    cls = type(module)
    # Distinct layers can select different theta values from the same config.
    fields = ("head_size", "rotary_dim", "base", "is_neox_style", "scaling_factor",
              "mrope_section", "mrope_interleaved", "mrope_positions_factor")
    return (cls.__module__, cls.__qualname__, *(
        normalize_value(getattr(module, field, None)) for field in fields
    ))


@dataclass
class TensorEntry(native.TensorEntry):
    host_weight: HostWeightHandle | None = None
    # Validate layouts before rebuilding a single device handle.
    tensor_shape: tuple[int, ...] | None = None
    rotary_signature: tuple | None = None

    @classmethod
    def from_tensor(cls, tensor, kind):
        if tensor.device.type == "cpu":
            handle = get_host_weight_handle(tensor)
            if handle is not None:
                return cls(kind=kind, host_weight=handle)
        entry = super().from_tensor(tensor, kind)
        entry.tensor_shape = tuple(tensor.shape)
        return entry

    def matches_shape(self, target):
        return self.tensor_shape == tuple(target.shape) and (
            self.cpu_tensor is None or self.cpu_tensor.shape == target.shape
        )

    def layout(self):
        """Check the actual rebuild arguments without opening an IPC handle."""
        sources = (self.host_weight, self.cpu_tensor, self.ipc_args)
        if sum(source is not None for source in sources) != 1:
            raise CacheConfigMismatchError("Expected one IPC tensor storage")
        if self.host_weight is not None:
            return self.kind, self.host_weight.shape, self.host_weight.dtype
        if self.cpu_tensor is not None:
            shape, dtype = tuple(self.cpu_tensor.shape), self.cpu_tensor.dtype
        else:
            # torch.multiprocessing.reductions.rebuild_cuda_tensor
            shape, dtype = tuple(self.ipc_args[1]), self.ipc_args[5]
        if shape != self.tensor_shape:
            raise CacheConfigMismatchError("Inconsistent IPC tensor shape")
        return self.kind, shape, dtype

    def rebuild(self, device_index):
        if self.host_weight is not None:
            return self.host_weight.rebuild()
        if self.ipc_args is None:
            return super().rebuild(device_index)
        args = list(self.ipc_args)
        args[6] = device_index
        if args[7] is not None and args[8]:
            # Observe PyTorch's storage handoff, not just successful tensor
            # construction: rebuilding a view can fail *after* that handoff.
            args[4] = _StorageTransfer(self, args[4])
        return rebuild_cuda_tensor(*args)

    def close(self):
        if self.host_weight is not None:
            self.host_weight.close()
        args, self.ipc_args = self.ipc_args, None
        if args is not None and args[7] is not None and args[8]:
            # Unopened reduction: return its single producer reference just
            # as rebuild_cuda_tensor does on a storage-cache hit.
            args[4]._release_ipc_counter(args[11], args[12], device=args[6])


@dataclass
class _StorageTransfer:
    """Per-reduction hooks for the two ownership paths in rebuild_cuda_tensor."""

    entry: TensorEntry
    storage_cls: type

    def _new_shared_cuda(self, *args):
        storage = self.storage_cls._new_shared_cuda(*args)
        self.entry.ipc_args = None  # storage's deleter now owns the reference
        return storage

    def _release_ipc_counter(self, *args, **kwargs):
        self.storage_cls._release_ipc_counter(*args, **kwargs)
        self.entry.ipc_args = None  # existing storage was reused


def close_entries(entries):
    """Drain every pending reference without masking the original error."""
    for name, entry in entries.items():
        try:
            entry.close()
        except Exception:
            logging.getLogger(__name__).exception("Failed to close IPC tensor %s", name)


class WeightCacheState(NamedTuple):
    """Client-side decode of a daemon's get_state response payload."""

    entries: dict[str, TensorEntry]
    """Model tensors, exported as CUDA IPC handles or shipped by value."""
    aliases: dict[str, str]
    """Duplicate (tied) weight names aliased to their canonical entry."""
    attrs: dict[str, bool]
    """Python-side flags set by load_weights, e.g. EAGLE ownership flags."""
    daemon_generation: str | None = None
    """Identity binding subsequent control requests to the exporting daemon."""
    watch_socket: socket.socket | None = None
    """Local duplicate of the original state connection, never serialized."""
    loaded_attention_layout: str | None = None
    """A draft can inherit the target's layer order during construction."""
    loaded_rope_hash: str | None = None
    """Core's RoPE fingerprint after the producer constructed the model."""
    quant_changes: dict | None = None
    """Changed quantized tensors, from constructor to packed storage."""
