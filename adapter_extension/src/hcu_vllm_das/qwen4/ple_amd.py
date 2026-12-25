# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE loader overrides; execution kernels remain upstream."""

from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import get_etp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.parameter import PerTensorScaleParameter
from vllm.models.qwen4_exp.amd import ple_layer
from vllm.models.qwen4_exp.common import ngram_embedding
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
)
from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

_PLE_CHECKPOINT_LOAD = ContextVar("qwen4_ple_checkpoint_load", default=None)


def _checkpoint_row_names(method, *, broadcast):
    # Core's exact IPC method validates scale values but not row coverage.
    # Use the same contract when inferred INT8 is loaded directly from disk.
    if type(method) is getattr(ngram_embedding, "Qwen4ExpPLEPerRowEmbeddingMethod", None):
        return ("weight", "weight_scale")
    if broadcast and hasattr(method, "broadcast_row_names"):
        return method.broadcast_row_names
    return getattr(method, "checkpoint_row_names", ())


@torch.inference_mode()
def _clear_broadcast_padding(session):
    # Local replay bypasses Core's whole-table padding fill. Only after
    # layerwise finish are the final (possibly inference) parameters live.
    for table, names in session.get("padding", ()):
        indices = table.shard_indices
        rows = indices.org_vocab_end_index - indices.org_vocab_start_index
        for name in names:
            param = table.get_parameter(name)
            if rows < param.shape[0]:
                param[rows:].zero_()


def _validate_checkpoint(model):
    from .ple import _validate_row_intervals, validate_ple_checkpoint

    update = getattr(model, "_hcu_ple_update_state", None)
    session = _PLE_CHECKPOINT_LOAD.get() if update is None else update
    if "invalid_ple_row" in session:
        raise ValueError(session["invalid_ple_row"])
    validate_ple_checkpoint(model)
    broadcast = session.get("broadcast", False)
    completed = []
    embeddings = []
    for layer in model.modules():
        if not isinstance(layer, HcuQwen4NGramEmbedding):
            continue
        embeddings.append(layer)
        table = layer.ngram_embedding
        names = _checkpoint_row_names(table.quant_method, broadcast=broadcast)
        if names:
            state = session.get(layer, {})
            rows = state.get("rows")
            # The Worker drains all transfers before validation. An invalid
            # late scale must reject the update before *any* table is replayed.
            if state.get("invalid_scales") and torch.stack(state["invalid_scales"]).any():
                raise ValueError("PLE checkpoint has invalid row scales")
            # A first disk load must supply the entire local table. Later
            # updates may omit it, but must be complete if they touch it.
            initial = (
                update is None
                and not getattr(table, "_hcu_ple_rows_loaded", False)
                and not getattr(table, "_host_weight_consumer", False)
                and get_layerwise_info(table).kernel_tensors is None
            )
            if initial or rows is not None:
                _validate_row_intervals(
                    table, rows or {name: [] for name in names},
                    broadcast=broadcast,
                )
                completed.append(layer)
                if broadcast:
                    session.setdefault("padding", []).append((table, names))
    # Core can write back as soon as one rank has all its rows. Replay
    # staged local slices only after checking every touched broadcast table.
    for layer in completed:
        for param, value, start in session.get(layer, {}).pop("pending", ()):
            param.weight_loader(param, value, checkpoint_start=start)
        layer.ngram_embedding._hcu_ple_rows_loaded = True
    # Hash-only updates may have no entries in completed. Both a full set
    # and filling in omitted buffers can trigger immediate Core writeback.
    for layer in embeddings:
        pending = session.get(layer, {}).pop("pending_buffers", {})
        if pending:
            layer._replay_hash_buffers(pending, session.setdefault("hash_undo", []))
        layer._complete_hash_buffer_reload()


def ple_weight_update(model, action):
    """Keep one checkpoint ledger across a trainer's start/update/finish RPCs."""
    from .ple import begin_ple_checkpoint, end_ple_checkpoint, restore_pending_reload

    if action == "start":
        if getattr(model, "_hcu_ple_update_state", None) is not None:
            raise RuntimeError("PLE weight update is already active")
        begin_ple_checkpoint(model)
        # Dense NCCL broadcasts the same checkpoint to every rank. Disk and
        # rank-specific transfers must still check only the local partition.
        config = getattr(get_current_vllm_config_or_none(), "weight_transfer_config", None)
        model._hcu_ple_update_state = {"broadcast": getattr(config, "backend", None) == "nccl"}
    elif getattr(model, "_hcu_ple_update_state", None) is not None:
        if action == "validate":
            _validate_checkpoint(model)
        else:
            try:
                if action == "abort":
                    restore_pending_reload(model)
                    # Core may have already finalized a layer before a later
                    # loader or the Worker finish hook failed.
                    for buffer, old in model._hcu_ple_update_state.get("hash_undo", ()):
                        default_weight_loader(buffer, old)
                elif action == "end":
                    _clear_broadcast_padding(model._hcu_ple_update_state)
            finally:
                end_ple_checkpoint(model)
                del model._hcu_ple_update_state


@contextmanager
def ple_checkpoint_loading(model=None):
    """Keep checkpoint coverage and scale agreement across child-loader reentry."""
    if _PLE_CHECKPOINT_LOAD.get() is not None:
        yield
        return
    session = getattr(model, "_hcu_ple_update_state", None)
    token = _PLE_CHECKPOINT_LOAD.set({} if session is None else session)
    try:
        if model is not None and session is None:
            from .ple import begin_ple_checkpoint

            begin_ple_checkpoint(model)
        yield
        if model is not None and session is None:
            _validate_checkpoint(model)
    except Exception:
        if model is not None and session is None:
            from .ple import restore_pending_reload

            restore_pending_reload(model)
        raise
    finally:
        if model is not None and session is None:
            from .ple import end_ple_checkpoint

            end_ple_checkpoint(model)
        _PLE_CHECKPOINT_LOAD.reset(token)


def _load_scalar_scale(parameter, loaded_weight, name, scalar_scales):
    """Global and split keys share one replicated scale for the whole table."""
    if loaded_weight.numel() != 1:
        raise ValueError("PLE global scale must contain one value")
    scale = loaded_weight.to(dtype=parameter.dtype).item()
    if not isfinite(scale) or scale <= 0:
        raise ValueError("PLE global scale must be positive and finite")
    if name in scalar_scales and scalar_scales[name] != scale:
        raise ValueError("PLE scalar FP8 scales must agree across checkpoint shards")
    scalar_scales[name] = scale
    parameter.weight_loader(parameter, loaded_weight)


class HcuQwen4NGramEmbedding(ple_layer.Qwen4ExpNGramEmbedding):
    _lookahead = False
    _pending_ids = None
    _previous_mlp = None

    @staticmethod
    def _pinned_embedding_cls():
        # Strict preload may install its shared allocator after model import.
        # Keep the public base class for isinstance checks during loading.
        return ple_layer.Qwen4ExpPLEPinnedHostEmbedding

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        prefix: str,
        layer_name: str,
        *,
        data_parallel_rank: int = 0,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.use_sequence_parallel = use_sequence_parallel
        self.embedding_dim = embedding_dim
        self.layer_name = layer_name
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if embedding_dim % self.ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{embedding_dim} % {self.ngram_heads} != 0"
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        if self.split_ngram_parts <= 0:
            raise ValueError("split_ngram_parts must be positive")

        multipliers = self._make_layer_multipliers(
            ngram_size=self.ngram_size,
            unigram_vocab_size=self.unigram_vocab_size,
            seed=int(getattr(config, "seed", 1234)),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        sizes, offsets, total_vocab_size = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab_size = round_up(total_vocab_size, divisor)
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        embedding_prefix = f"{prefix}.ngram_embedding"
        embedding_quant_method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            quant_config,
            embedding_prefix,
            getattr(config, "ple_embedding_dtype", None),
            split_ngram_parts=self.split_ngram_parts,
        )
        if isinstance(embedding_quant_method, Qwen4ExpPLENvFp4EmbeddingMethod):
            raise NotImplementedError(
                "NVFP4 Qwen4Exp PLE tables are not supported on ROCm yet; use a "
                "checkpoint with a BF16 or FP8 PLE table."
            )
        engram_config = get_current_vllm_config().engram_config
        embedding_cls = (
            self._pinned_embedding_cls()
            if engram_config is not None and engram_config.cpu_offload
            else Qwen4ExpPLEDeviceEmbedding
        )
        # A TP reduce-scatter covers all vocabulary owners only when ETP=TP.
        self.use_reduce_scatter = (
            self.use_sequence_parallel
            and get_etp_group().world_size == get_tp_group().world_size
        )
        self.ngram_embedding = embedding_cls(
            padded_vocab_size,
            self.head_dim,
            params_dtype=params_dtype,
            padding_size=divisor,
            prefix=embedding_prefix,
            embedding_method=embedding_quant_method,
            num_ngram_heads=self.ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=not self.use_reduce_scatter,
        )
        logger.info(
            "Initialized PLE embedding %s: "
            "quantization_config=%s, quantization_method=%s, "
            "weight_dtype=%s, weight_device=%s, pinned=%s",
            embedding_prefix,
            type(quant_config).__name__,
            type(embedding_quant_method).__name__,
            self.ngram_embedding.weight.dtype,
            self.ngram_embedding.weight.device,
            self.ngram_embedding.weight.is_pinned(),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return full embeddings or a token shard after combining vocabulary owners."""
        input_ids = input_ids.reshape(-1)
        if self._lookahead:
            ids, self._pending_ids = self._pending_ids, None
            mlp, self._previous_mlp = self._previous_mlp, None
            if ids is None or mlp is None or ids.shape[0] != input_ids.shape[0]:
                raise RuntimeError("Missing or mismatched Qwen4Exp PLE lookahead")
            table = self.ngram_embedding
            output = torch.ops.vllm.hcu_ple_finish(
                ids, mlp, self.layer_name, self.embedding_dim,
                table.embedding_method.lookup_dtype(table),
            )
            return self._sp_shard_embeddings(output) if self.use_sequence_parallel else output
        ngram_ids = input_ids.new_empty(
            (input_ids.shape[0], self.ngram_heads), dtype=torch.int64
        )
        torch.ops.vllm.qwen4_exp_amd_ple_ngram_ids(
            input_ids,
            query_start_loc,
            ngram_context,
            ngram_ids,
            self.layer_name,
        )
        embedding = self.ngram_embedding
        if embedding.supports_prefetch:
            output = ngram_ids.new_empty(
                (ngram_ids.shape[0], self.embedding_dim),
                dtype=embedding.embedding_method.lookup_dtype(embedding),
            )
            torch.ops.vllm.qwen4_exp_amd_ple_ngram_embedding_pinned(
                ngram_ids,
                output,
                self.layer_name,
            )
        else:
            output = ngram_ids.new_empty(
                (ngram_ids.shape[0], self.embedding_dim),
                dtype=embedding.params_dtype,
            )
            torch.ops.vllm.qwen4_exp_amd_ple_ngram_embedding(
                ngram_ids,
                output,
                self.layer_name,
            )
        if not self.use_sequence_parallel:
            return output
        return self._sp_shard_embeddings(output)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with ple_checkpoint_loading(self):
            return self._load_weights(weights)

    def _replay_hash_buffers(self, pending, undo):
        kernel = get_layerwise_info(self).kernel_tensors
        for name, value in pending.items():
            buffer = self.get_buffer(name)
            live = kernel[1][name] if kernel is not None else buffer
            undo.append((live, live.detach().clone()))
            loader = getattr(buffer, "weight_loader", default_weight_loader)
            loader(buffer, value)

    def _complete_hash_buffer_reload(self):
        """Keep optional, omitted buffers out of uninitialized staging storage."""
        info = get_layerwise_info(self)
        if info.kernel_tensors is None or not info.loaded_weights:
            return
        retained = info.kernel_tensors[1]
        supplied = {name for name, _ in info.loaded_weights}
        for name in (
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        ):
            if name not in supplied:
                buffer = self.get_buffer(name)
                buffer.weight_loader(buffer, retained[name])

    def _load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load hash buffers and checkpoint-split embedding rows."""
        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        regular_weights: list[tuple[str, torch.Tensor]] = []
        scale_load = _PLE_CHECKPOINT_LOAD.get()
        load_state = {} if scale_load is None else scale_load.setdefault(self, {})
        scalar_scales = load_state.setdefault("scales", {})
        supplied_buffers = load_state.setdefault("buffers", set())
        shard_prefix = "ngram_embedding.shard_"
        embedding = self.ngram_embedding
        broadcast = bool(scale_load and scale_load.get("broadcast"))
        names = _checkpoint_row_names(embedding.quant_method, broadcast=broadcast)
        local_record = getattr(embedding.quant_method, "record_checkpoint_rows", None)
        if names:
            from .ple import record_row_interval

            def record_rows(table, name, *args):
                # A non-local shard still touches the table on this rank.
                if "rows" not in load_state:
                    load_state["rows"] = {key: [] for key in names}
                record_row_interval(load_state["rows"], table, name, *args, broadcast=broadcast)
                if local_record is not None:
                    local_record(table, name, *args)
        else:
            record_rows = local_record
        if isinstance(embedding, Qwen4ExpPLEPinnedHostEmbedding):
            get_layerwise_info(embedding).restore_device = torch.device("cpu")

        for name, loaded_weight in weights:
            leaf_name = name.rsplit(".", 1)[-1]
            if leaf_name.startswith("hashstats_") or leaf_name == "token_lookup":
                continue
            # Core casts to the destination dtype while copying rows. A cast
            # cannot reconstruct the serialized INT8 codes from float weights.
            if (
                leaf_name == "weight"
                and (name == "ngram_embedding.weight" or name.startswith(shard_prefix))
                and embedding.weight.dtype == torch.int8
                and loaded_weight.dtype != torch.int8
            ):
                error = f"Expected INT8 PLE weight for {name}, got {loaded_weight.dtype}"
                if not broadcast:
                    raise ValueError(error)
                # All ranks must finish receiving before validate rejects the
                # update. Never stage or replay this tensor, even on its owner.
                scale_load.setdefault("invalid_ple_row", error)
                continue
            if name in persistent_buffers:
                if name in supplied_buffers:
                    raise ValueError(f"Duplicate PLE checkpoint buffer: {name}")
                supplied_buffers.add(name)
                buffer = persistent_buffers[name]
                if buffer.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected "
                        f"{tuple(buffer.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                if broadcast:
                    # The packed transport can reuse this storage immediately.
                    pending = load_state.setdefault("pending_buffers", {})
                    pending[name] = loaded_weight.detach().clone()
                else:
                    loader = getattr(buffer, "weight_loader", default_weight_loader)
                    loader(buffer, loaded_weight)
                loaded.add(name)
                continue
            if name.startswith(shard_prefix):
                shard_text, separator, parameter_name = name[
                    len(shard_prefix) :
                ].partition(".")
                if not separator or not shard_text.isdigit():
                    regular_weights.append((name, loaded_weight))
                    continue
                shard_index = int(shard_text)
                if shard_index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE embedding shard index {shard_index} exceeds "
                        f"split_ngram_parts={self.split_ngram_parts}"
                    )
                parameter = embedding.get_parameter(parameter_name)
                if isinstance(parameter, PerTensorScaleParameter):
                    _load_scalar_scale(
                        parameter, loaded_weight, parameter_name, scalar_scales
                    )
                    loaded.add(f"ngram_embedding.{parameter_name}")
                    continue
                if getattr(parameter, "output_dim", None) != 0:
                    raise ValueError(
                        f"PLE shard parameter {parameter_name!r} must be row-sharded"
                    )
                shard_size = (
                    embedding.org_vocab_size + self.split_ngram_parts - 1
                ) // self.split_ngram_parts
                checkpoint_start = shard_index * shard_size
                expected_rows = max(
                    0,
                    min(shard_size, embedding.org_vocab_size - checkpoint_start),
                )
                description = f"embedding shard {shard_index}"
            elif name == f"ngram_embedding.{leaf_name}" and (
                (broadcast and leaf_name in names)
                or (
                    leaf_name in ("weight", "weight_scale")
                    and embedding.weight.dtype == torch.int8
                )
            ):
                parameter_name = leaf_name
                parameter = embedding.get_parameter(parameter_name)
                checkpoint_start = 0 if broadcast else None
                expected_rows = embedding.org_vocab_size
                description = parameter_name
            else:
                if name == "ngram_embedding.weight_scale" and isinstance(
                    embedding.weight_scale, PerTensorScaleParameter
                ):
                    _load_scalar_scale(
                        embedding.weight_scale, loaded_weight, "weight_scale", scalar_scales
                    )
                    loaded.add(name)
                    continue
                if record_rows is not None and name in (
                    "ngram_embedding.weight",
                    "ngram_embedding.weight_scale",
                ):
                    parameter_name = name.removeprefix("ngram_embedding.")
                    record_rows(embedding, parameter_name)
                regular_weights.append((name, loaded_weight))
                continue

            # Validate before recording coverage. Core's whole-table copy_ can
            # otherwise broadcast a single checkpoint column across the row.
            expected_shape = (expected_rows, *parameter.shape[1:])
            if tuple(loaded_weight.shape) != expected_shape:
                error = (
                    f"Shape mismatch for PLE {description}: "
                    f"expected {expected_shape}, got {tuple(loaded_weight.shape)}"
                )
                if not broadcast:
                    raise ValueError(error)
                # Keep receiving subsequent broadcasts. Reject the transaction
                # before replay, even on ranks that do not own these rows.
                scale_load.setdefault("invalid_ple_row", error)
                continue
            if record_rows is not None:
                record_rows(embedding, parameter_name, checkpoint_start, expected_rows)
            if checkpoint_start is None:
                # Retain Core's TP slicing and padding for a whole disk table.
                regular_weights.append((name, loaded_weight))
                continue
            loaded.add(f"ngram_embedding.{parameter_name}")
            stage = broadcast and parameter_name in names
            if stage and parameter_name == "weight_scale":
                # Check the stored dtype on every rank, including non-local
                # rows. Defer rejection until the Worker drains the transfer.
                loaded_weight = loaded_weight.to(dtype=parameter.dtype)
                invalid = (~torch.isfinite(loaded_weight) | (loaded_weight <= 0)).any()
                load_state.setdefault("invalid_scales", []).append(invalid)
            overlap = PLEVocabParallelEmbedding._compute_shard_overlap(
                embedding, checkpoint_start=checkpoint_start, checkpoint_rows=expected_rows,
            )
            if overlap is None:
                continue
            if stage:
                # Packed receive buffers may be reused immediately. Keep
                # only owned rows, off device, until the transfer drains.
                local = loaded_weight.narrow(0, overlap.source_start, overlap.row_count)
                load_state.setdefault("pending", []).append((
                    parameter, local.detach().to("cpu", copy=True),
                    checkpoint_start + overlap.source_start,
                ))
            else:
                parameter.weight_loader(
                    parameter, loaded_weight, checkpoint_start=checkpoint_start,
                )

        if regular_weights:
            loaded.update(AutoWeightsLoader(self).load_weights(regular_weights))
        return loaded
