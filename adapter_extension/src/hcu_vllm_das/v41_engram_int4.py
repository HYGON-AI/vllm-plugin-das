# SPDX-License-Identifier: Apache-2.0
"""Private V4.1 host tables with per-block INT4 embeddings or native FP8."""

from copy import copy

import torch
from vllm.config import get_current_vllm_config
from vllm.models.deepseek_v41.common import engram as native
from vllm.triton_utils import tl, triton

from .engram_host import allocate_registered, allocate_table, check_table_storage
from .quantization.ct_w4a8_schema import validate_int4_engram


# Eight is the offset-binary INT4 code for a zero value. Repeating it in
# every nibble gives a zero-valued packed row after ``value - 8``.
_INT4_DUMMY_PACKED_ZERO = -0x77777778  # signed int32 representation of 0x88888888


class PrivateEngramLayout:
    """Keep Core's hash layout, leaving INT4 storage to PrivateEngramEmbedding."""

    @staticmethod
    def from_config(config):
        quant = getattr(config, "quantization_config", None) or {}
        if not getattr(config, "engram_layer_ids", None) or quant.get("engram_embed_quant") != "int4":
            return native.EngramLayout.from_config(config)
        cfg = get_current_vllm_config()
        settings = cfg.engram_config
        if (getattr(cfg.quant_config, "engram_embed_int4", False) is not True
                or not settings or not settings.cpu_offload
                or settings.dp_shared_memory or settings.use_thp):
            raise ValueError("INT4 Engram requires a private INT4 host table")
        validate_int4_engram(quant)
        if config.engram_head_dim != 256:
            raise ValueError("INT4 Engram requires head_dim=256")

        # Only the storage format is private. Preserve Core's validation of
        # layer coverage and block size, and never select its MXFP4 decoder.
        view = copy(config)
        view.quantization_config = dict(quant)
        del view.quantization_config["engram_embed_quant"]
        del view.quantization_config["engram_embed_scale_dtype"]
        layout = native.EngramLayout.from_config(view)
        layout.row_bytes = layout.head_dim // 2
        return layout


def map_embedding_weights(weights, layers):
    """Validate the three checkpoint entries in any order, without buffering shards.

    Keep the native parameter names and head-shard loader. The HCU mapper
    already understands embed.weight and embed.weight_scale.
    """
    tables = {}
    for i, layer in enumerate(layers):
        if getattr(layer, "engram", None) is not None:
            table = layer.engram.embed_tokens
            if not getattr(table, "_hcu_int4", False):
                raise ValueError(f"Layer {i} does not own an INT4 Engram table")
            tables[f"layers.{i}.engram.embed"] = table.num_embeddings
    if not tables:
        raise ValueError("No INT4 Engram tables found in the model")

    fields = {"weight_packed", "weight_scale", "weight_shape"}
    pending = {(key, field) for key in tables for field in fields}
    for name, tensor in weights:
        # Runtime names bypass the checkpoint keys in pending but can load
        # the same parameters after HCU mapping and native scale remapping.
        if ".engram.embed_tokens." in name:
            raise ValueError(f"Unexpected INT4 Engram parameter alias: {name}")
        if ".engram.embed." not in name:
            yield name, tensor
            continue
        key, _, field = name.rpartition(".")
        if (key, field) not in pending:
            raise ValueError(f"Unexpected or duplicate INT4 Engram tensor: {name}")
        pending.remove((key, field))
        rows = tables[key]
        if field == "weight_shape":
            if (tensor.dtype != torch.int64 or tensor.shape != (2,)
                    or tensor.tolist() != [rows, 256]):
                raise ValueError(f"Expected {name} to describe [{rows}, 256]")
            continue
        if field == "weight_packed":
            dtype, width = torch.int32, 32
            name = key + ".weight"
        else:
            dtype, width = torch.bfloat16, 8
        if tensor.dtype != dtype or tensor.shape != (rows, width):
            raise ValueError(f"Expected {key}.{field} to be {dtype} [{rows}, {width}]")
        yield name, tensor
    if pending:
        raise ValueError(f"Missing INT4 Engram checkpoint entries: {sorted(pending)}")


@triton.jit
def _lookup_int4(weight, scales, ids, out, start, end, rows, stride_t, stride_h,
                 HEAD_START: tl.constexpr, HEADS: tl.constexpr, TOTAL: tl.constexpr,
                 BLOCK: tl.constexpr):
    # 256 values per row, eight low-to-high offset-binary nibbles per int32.
    word = tl.arange(0, 32)
    shift = tl.arange(0, 8) * 4
    for base in tl.range(tl.program_id(0) * BLOCK, rows, tl.num_programs(0) * BLOCK):
        row = base + tl.arange(0, BLOCK)
        head = HEAD_START + row % HEADS
        token = (row // HEADS).to(tl.int64)
        index = tl.load(ids + token * stride_t + head * stride_h,
                        mask=(row < rows) & (head < TOTAL), other=-1)
        owned = (index >= start) & (index < end)
        # A shard can span more than 2**31 elements. Widen before multiplying.
        local = tl.where(owned, index - start, 0).to(tl.int64)
        packed = tl.load(weight + local[:, None] * 32 + word[None, :],
                         mask=owned[:, None], other=0)
        scale = tl.load(scales + local[:, None] * 8 + word[None, :] // 4,
                        mask=owned[:, None], other=0.0)
        values = ((packed[:, :, None] >> shift[None, None, :]) & 15) - 8
        decoded = values.to(tl.float32) * scale[:, :, None].to(tl.float32)
        # Round finite products to nearest-even explicitly. Triton 3.7's
        # interpreter truncates the low word on a float32 -> bfloat16 cast.
        bits = decoded.to(tl.uint32, bitcast=True)
        high = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).to(tl.uint16)
        result = high.to(tl.bfloat16, bitcast=True)
        cols = tl.arange(0, 256)
        tl.store(out + row[:, None] * 256 + cols[None, :],
                 tl.reshape(result, (BLOCK, 256)),
                 mask=row[:, None] < rows)


class PrivateEngramEmbedding(native.ParallelEngramEmbedding):
    """Share native sharding, registered storage checks and UVA view lifetime."""

    _allocator = staticmethod(allocate_registered)

    def __init__(self, *args, quant_config=None, **kwargs):
        self._hcu_int4 = getattr(quant_config, "engram_embed_int4", False) is True
        super().__init__(*args, **kwargs)
        if self._hcu_int4 and self.cpu_offload and not self.weight.is_meta:
            # The native constructor installs FP8/E8M0 dummy attributes.
            # INT4 uses offset-binary nibbles and real BF16 scales, so the
            # packed zero code with scale 1.0 decodes to a zero row.
            self.weight.dummy_weight_value = _INT4_DUMMY_PACKED_ZERO
            self.weight_scale_inv.dummy_weight_value = 1.0

    @property
    def table_bytes(self):
        return self.weight.nbytes + self.weight_scale_inv.nbytes

    def _allocate_weights(self):
        if self._hcu_int4 and (self.dim != 256 or self.block_size != 32):
            raise ValueError("INT4 Engram requires head_dim=256 and block_size=32")
        if torch.get_default_device().type == "meta":
            if self._hcu_int4:
                return (torch.empty(self.part_num_embeddings, 32, dtype=torch.int32),
                        torch.empty(self.part_num_embeddings, 8, dtype=torch.bfloat16))
            return super()._allocate_weights()
        return allocate_table(self, allocator=self._allocator)

    def _storage(self):
        check_table_storage(self)
        return super()._storage()

    def lookup(self, indices, out, background=False):
        if not self._hcu_int4:
            return super().lookup(indices, out, background=background)
        if (indices.ndim != 2 or indices.shape[1] != self.n_hash_cols
                or indices.dtype not in (torch.int32, torch.int64)
                or out.shape != (indices.shape[0], self.part_n_hash_cols, 256)
                or not out.is_contiguous() or out.dtype != torch.bfloat16
                or indices.device != out.device):
            raise ValueError("INT4 Engram requires [tokens, heads] IDs and contiguous BF16 rows")
        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        weight, scales = self._storage()
        limit = max(1, self._num_sms // 2) if background else self._num_sms
        grid = min(triton.cdiv(rows, 16), limit)
        _lookup_int4[(grid,)](
            weight, scales, indices, out, self.vocab_start_idx, self.vocab_end_idx,
            rows, *indices.stride(), HEAD_START=self.head_start,
            HEADS=self.part_n_hash_cols, TOTAL=self.n_hash_cols, BLOCK=16,
        )
