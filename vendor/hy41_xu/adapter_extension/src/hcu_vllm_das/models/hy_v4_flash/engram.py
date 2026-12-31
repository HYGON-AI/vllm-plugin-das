# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash frozen n-gram embeddings with TP head sharding and V2 lookback."""

from .fused import lookup_norm as _lookup_d8
from .correction import project as _packed_engram
PACK_PROJ=True
FUSE_LOOKUP=False
from contextlib import nullcontext
from weakref import ref

import numpy as np
import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.config import CompilationMode
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.deepseek_v41.common.engram import NgramHashState
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from .engram_ops import get_engram_cpu_offload, lookup_rows

logger = init_logger(__name__)

_FLASH_ENGRAM_OP = "vllm::hcu_hyv4_flash_engram_hashes"


@eager_break_during_capture
def _flash_engram_hashes_impl(
    input_ids: torch.Tensor,
    lookback: torch.Tensor | None,
    layer_name: str,
    output: torch.Tensor,
) -> None:
    context = get_forward_context()
    layer = context.no_compile_layers[layer_name]
    owner_ref = getattr(layer, "_hcu_flash_engram_hash_owner", None)
    owner = owner_ref() if owner_ref is not None else None
    attention_ref = getattr(owner, "_engram_attention_owner_ref", None)
    if owner is None or attention_ref is None or attention_ref() is not layer:
        raise RuntimeError("Flash Engram leaf has no live matching owner")
    metadata = context.attn_metadata
    # CUDA dispatch is production-only. The CPU arm is exercised solely by
    # the isolated test's explicit CPU registration, never by model admission.
    device_scope = (
        torch.cuda.device(input_ids.device) if input_ids.is_cuda else nullcontext()
    )
    with device_scope:
        output.copy_(owner.prepare_hashes(
            input_ids, lookback,
            metadata[layer_name] if isinstance(metadata, dict) else None,
        ))


def _flash_engram_hashes_fake(
    input_ids: torch.Tensor,
    lookback: torch.Tensor | None,
    layer_name: str,
    output: torch.Tensor,
) -> None:
    # Output is allocated by the caller. Fake propagation must not read owners,
    # metadata or profile branches, nor publish a production CPU implementation.
    return None


direct_register_custom_op(
    op_name="hcu_hyv4_flash_engram_hashes",
    op_func=_flash_engram_hashes_impl,
    mutates_args=["output"],
    dispatch_key="CUDA",  # HCU and NVIDIA both dispatch here, never on CPU.
    fake_impl=_flash_engram_hashes_fake,
)


class FlashEngramLayout:
    def __init__(self, config):
        self.layer_ids = tuple(config.engram_layer_ids or ())
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_heads = config.engram_n_head_per_ngram
        self.head_dim = config.engram_n_embed_per_ngram // self.n_heads
        self.pad_token_id = config.engram_pad_id
        self.vocab_size = config.vocab_size
        self.seed = config.engram_seed
        self.lookup_table = None
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("engram_pad_id is outside the vocabulary")
        groups = config.engram_layer_head_vocab_sizes
        self.primes = tuple(
            groups.get(str(layer), groups.get(layer)) for layer in self.layer_ids
        )
        flat = [[p for order in group for p in order] for group in self.primes]
        self.offsets = np.array(
            [np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64
        )
        if any(sum(sizes) > np.iinfo(np.int32).max for sizes in flat):
            raise ValueError("Engram flattened bucket offsets must fit int32")

    def load_lookup(self, value):
        if (
            value.dtype not in (torch.int32, torch.int64)
            or value.ndim != 1
            or not 0 < value.numel() <= self.vocab_size
        ):
            raise ValueError("Invalid frozen Engram token map")
        lookup = value.detach().cpu().numpy()
        if np.any(lookup < 0) or np.any(lookup > np.iinfo(np.int32).max):
            raise ValueError("Invalid frozen Engram token map")
        if self.lookup_table is not None:
            if not np.array_equal(self.lookup_table, lookup):
                raise ValueError("Engram layers must share the same token map")
            return False
        self.compressed_vocab_size = int(lookup.max()) + 1
        self.lookup_table = lookup.copy()
        self.token_map = lookup.tolist()
        self.token_map.extend(range(len(self.token_map), self.vocab_size))
        bound = max(1, (np.iinfo(np.int64).max // self.compressed_vocab_size) // 2)
        self.multipliers = np.stack(
            [
                np.random.default_rng(self.seed + 10007 * layer).integers(
                    0, bound, size=self.max_ngram_size, dtype=np.int64
                )
                * 2
                + 1
                for layer in self.layer_ids
            ]
        )

        return True


def head_range(sizes, tp, rank):
    if not 1 <= tp <= len(sizes) or not 0 <= rank < tp:
        raise ValueError("Engram requires at least one complete hash head per TP rank")
    prefix = np.cumsum([0, *sizes]).tolist()
    boundaries = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        candidates = range(boundaries[-1] + 1, len(sizes) - (tp - r) + 1)
        boundaries.append(min(candidates, key=lambda i: abs(prefix[i] - target)))
    boundaries.append(len(sizes))
    return boundaries[rank], boundaries[rank + 1]


class FlashNgramHashState(NgramHashState):
    def __init__(self, config, *, dummy=False):
        nn.Module.__init__(self)
        layout = FlashEngramLayout(config)
        self.layout: FlashEngramLayout = layout  # type: ignore[assignment]
        self.lookback_depth = self.layout.max_ngram_size - 1
        self.block_size = 1
        self.use_slot_cache = False
        self._cache = None
        self.pad_id = 0
        self.visual_token_ids: tuple[int, ...] = ()
        self.register_buffer(
            "token_map",
            torch.zeros(config.vocab_size, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "multipliers",
            torch.zeros(
                len(self.layout.layer_ids),
                self.layout.max_ngram_size,
                dtype=torch.int64,
            ),
            persistent=False,
        )
        for name, values in (
            ("primes", self.layout.primes),
            ("offsets", self.layout.offsets),
        ):
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.int64), persistent=False
            )
        if dummy:
            self.load_lookup(torch.arange(config.vocab_size, device="cpu"))

    def load_lookup(self, value):
        if self.layout.load_lookup(value):
            self.token_map.copy_(
                torch.as_tensor(
                    self.layout.token_map,
                    dtype=torch.int32,
                    device=self.token_map.device,
                )
            )
            self.multipliers.copy_(
                torch.as_tensor(self.layout.multipliers, device=self.multipliers.device)
            )
            self.pad_id = self.layout.token_map[self.layout.pad_token_id]

    def bind_attention_owner(self, layer, vllm_config):
        previous = getattr(self, "_engram_attention_owner_ref", None)
        binding = getattr(layer, "_hcu_flash_engram_hash_owner", None)
        if previous is not None and previous() is not layer:
            raise RuntimeError("Flash Engram hash state already has another attention owner")
        if binding is not None and binding() is not self:
            raise RuntimeError("Flash attention already has another Engram hash owner")
        self._engram_attention_owner_ref = ref(layer)
        layer._hcu_flash_engram_hash_owner = ref(self)
        compilation = vllm_config.compilation_config
        if compilation.mode != CompilationMode.VLLM_COMPILE:
            return
        if compilation.splitting_ops is None:
            parallel = vllm_config.parallel_config
            compilation.set_splitting_ops_for_v1(
                all2all_backend=parallel.all2all_backend,
                data_parallel_size=parallel.data_parallel_size,
            )
        existing = list(compilation.splitting_ops)
        if _FLASH_ENGRAM_OP not in existing:
            compilation.splitting_ops = [*existing, _FLASH_ENGRAM_OP]

    def prepare_hashes_with_output(self, input_ids, lookback, layer_name, output):
        # Keep profile-time metadata=None out of the cached compiled graph.
        # PIECEWISE runs this leaf live; FULL captures its persistent GPU inputs.
        torch.ops.vllm.hcu_hyv4_flash_engram_hashes(
            input_ids, lookback, layer_name, output
        )

    def prepare_hashes(self, input_ids, lookback, metadata):
        tokens = input_ids.numel()
        if (
            metadata is None
            or tokens == 0
            or metadata.num_actual_tokens == 0
            or metadata.seq_lens.numel() == 0
        ):
            return input_ids.new_full(
                (len(self.layout.layer_ids), tokens, self.offsets.shape[1]),
                -1,
                dtype=torch.int32,
            )
        if self.layout.lookup_table is None:
            raise ValueError("Missing checkpoint Engram token map")
        if (lookback is None or lookback.ndim != 2
                or lookback.shape[1] != self.lookback_depth
                or lookback.shape[0] < metadata.seq_lens.numel()):
            raise ValueError("Flash Engram requires V2 lookback_token_ids")
        starts = metadata.query_start_loc
        rows = torch.arange(tokens, device=input_ids.device)
        requests = torch.searchsorted(starts[1:], rows, right=True)
        requests = requests.clamp_max(starts.numel() - 2).long()
        logical = (
            metadata.seq_lens[requests]
            - (starts[requests + 1] - starts[requests])
            + rows
            - starts[requests]
        ).long()
        dead = (input_ids < 0) | (input_ids >= self.token_map.numel())
        safe_ids = input_ids.clamp(0, self.token_map.numel() - 1)
        lookback_dead = lookback >= self.token_map.numel()
        safe_lookback = lookback.clamp(-1, self.token_map.numel() - 1)
        hashes = super().forward(
            safe_ids,
            logical,
            starts,
            dead,
            safe_lookback,
            lookback_dead,
            None,
            None,
        )
        offsets = self.offsets.unsqueeze(0)
        primes = self.primes.flatten(1).unsqueeze(0)
        hashes = torch.where(hashes < offsets, hashes + primes, hashes).int()
        no_hash = dead | (rows >= metadata.num_actual_tokens) | (rows >= starts[-1])
        no_hash |= input_ids == self.layout.pad_token_id
        for token_id in self.visual_token_ids:
            no_hash |= input_ids == token_id
        hashes.masked_fill_(no_hash[:, None, None], -1)
        return hashes.permute(1, 0, 2).contiguous()


class FlashEmbedding(nn.Module):
    def __init__(
        self, sizes, dim, dtype, cpu_offload, *, shared=None, ep_head=None, heads_per_rank=1
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = head_range(
            sizes, self.tp_size, get_tensor_model_parallel_rank()
        )
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        # Only storage is partitioned. The projection below consumes all heads.
        self.ep_head = ep_head
        if ep_head is not None:
            if (self.tp_size != 1 or len(sizes) != 16 or not 0 <= ep_head < 16
                    or dim != 96 or shared is not None or cpu_offload or dtype is not None):
                raise ValueError("Sharded Engram requires 16 BF16 heads of width 96 and TP1")
            self.vocab_start = sum(sizes[:ep_head])
            if heads_per_rank not in (1, 2) or ep_head % heads_per_rank:
                raise ValueError("Engram shards must own one head or an aligned pair")
            self.vocab_end = self.vocab_start + sum(sizes[ep_head : ep_head + heads_per_rank])
        self.num_embeddings = sum(sizes)
        self.n_hash_cols = len(sizes)
        self.dim = dim
        self.cpu_offload = cpu_offload
        self._shared = shared
        if shared is not None and (not cpu_offload or self.tp_size != 1 or dtype is not None):
            raise ValueError("Shared Flash Engram requires real checkpoint loading, CPU offload and TP1")
        if cpu_offload and not is_uva_available():
            raise RuntimeError("Flash Engram CPU offload requires UVA")
        rows = self.vocab_end - self.vocab_start
        storage = {"device": "cpu", "pin_memory": True} if cpu_offload else {}
        self.embedding = nn.Module()
        self.embedding.weight = nn.Parameter(
            torch.empty(
                (0,) if dtype is None else (rows, dim),
                dtype=dtype or torch.bfloat16,
                **storage,
            ),
            requires_grad=False,
        )
        self.fp8 = dtype == torch.float8_e4m3fn
        self.embedding.register_parameter("weight_scale_inv", None)
        if self.fp8:
            self.embedding.weight_scale_inv = nn.Parameter(
                torch.empty(rows, dtype=torch.bfloat16, **storage), requires_grad=False
            )
        loader = self._load_shard
        if shared is not None:
            owner = ref(self)

            def loader(parameter, value):
                module = owner()
                if module is None:
                    raise RuntimeError("Shared Flash Engram loader has no live owner")
                module._load_shard(parameter, value)

        for parameter in self.embedding.parameters():
            # A UVA view retains its CPU Parameter; a bound loader would retain
            # this module and its cached UVA view, preventing storage release.
            set_weight_attrs(parameter, {"weight_loader": loader})
        self._uva_weight = None
        self._uva_scale = None
        logger.info(
            "Flash Engram TP table: %d rows x %d, dtype=%s, cpu_offload=%s",
            rows,
            dim,
            dtype,
            cpu_offload,
        )

    def load_weight(self, leaf, value):
        if (self._shared is not None or self.ep_head is not None) and leaf != "weight":
            raise ValueError("This Flash Engram layout accepts BF16 weights without row scales")
        if leaf == "weight_scale_inv" and self.embedding.weight_scale_inv is None:
            self.embedding.weight_scale_inv = nn.Parameter(
                self.embedding.weight.new_empty(0, dtype=torch.bfloat16),
                requires_grad=False,
            )
            set_weight_attrs(
                self.embedding.weight_scale_inv, {"weight_loader": self._load_shard}
            )
        self._load_shard(getattr(self.embedding, leaf), value)

    def _load_shard(self, parameter, value):
        is_weight = parameter is self.embedding.weight
        expected = (
            (self.num_embeddings, self.dim) if is_weight else (self.num_embeddings,)
        )
        dtypes = (
            (torch.bfloat16, torch.float8_e4m3fn) if is_weight else (torch.bfloat16,)
        )
        if tuple(value.shape) != expected or value.dtype not in dtypes:
            raise ValueError(
                f"Invalid Engram table: {tuple(value.shape)}/{value.dtype}"
            )
        if self.ep_head is not None:
            if not is_weight or value.dtype != torch.bfloat16 or parameter.numel():
                raise ValueError("Sharded Engram requires a single BF16 checkpoint weight")
            if parameter.device.type != "cuda" or value.device.type != "cpu":
                raise ValueError("Sharded Engram requires CPU checkpoint and accelerator target")
        if parameter.numel() and parameter.dtype != value.dtype:
            raise ValueError("Engram table dtype changed during weight reload")
        if is_weight:
            if (
                value.dtype != torch.float8_e4m3fn
                and self.embedding.weight_scale_inv is not None
            ):
                raise ValueError("BF16 Engram table must not have FP8 row scales")
        elif self.embedding.weight.numel() and not self.fp8:
            raise ValueError("BF16 Engram table must not have FP8 row scales")
        if self._shared is not None:
            from .shared_engram import attach_registered

            if not is_weight or value.dtype != torch.bfloat16 or parameter.numel():
                raise ValueError("Shared Flash Engram supports one immutable BF16 weight load")
            spec, layer_id = self._shared
            parameter.data = attach_registered(spec, layer_id, value)
        elif parameter.numel() == 0:
            parameter.data = torch.empty(
                (self.vocab_end - self.vocab_start, *expected[1:]),
                dtype=value.dtype,
                device=parameter.device,
                pin_memory=self.cpu_offload,
            )
        if self._shared is None:
            default_weight_loader(parameter, value[self.vocab_start : self.vocab_end])
        if is_weight:
            self.fp8 = value.dtype == torch.float8_e4m3fn
        if is_weight and self.fp8 and self.embedding.weight_scale_inv is None:
            self.embedding.weight_scale_inv = nn.Parameter(
                parameter.new_empty(0, dtype=torch.bfloat16), requires_grad=False
            )
            set_weight_attrs(
                self.embedding.weight_scale_inv, {"weight_loader": self._load_shard}
            )
        self._uva_weight = None
        self._uva_scale = None
        if self.cpu_offload:
            weight = self.embedding.weight
            scale = self.embedding.weight_scale_inv
            if weight.numel():
                self._uva_weight = get_accelerator_view_from_cpu_tensor(weight)
            if scale is not None and scale.numel():
                self._uva_scale = get_accelerator_view_from_cpu_tensor(scale)

    def _lookup(self, parameter, indices, out, *, scale=False):
        view_name = "_uva_scale" if scale else "_uva_weight"
        # Resident weights already are accelerator tensors. Caching a Parameter
        # with setattr would register it a second time on this Module and move
        # the existing None attribute out of __dict__. AOT side-effect replay
        # then tries to delete that missing attribute on the next invocation.
        # Only CPU-offloaded weights need a separate cached UVA tensor view.
        view = parameter
        if self.cpu_offload:
            view = getattr(self, view_name)
            if view is None:
                view = get_accelerator_view_from_cpu_tensor(parameter)
                setattr(self, view_name, view)
        lookup_rows(view, indices, out, self.vocab_start, self.vocab_end)

    def forward(self, hashes):
        if self.ep_head is not None:
            raise RuntimeError("Sharded Engram lookups must be exchanged before the layer loop")
        indices = hashes[:, self.head_start : self.head_end].long().contiguous()
        shape = (*indices.shape, self.dim)
        rows = torch.empty(
            shape, dtype=self.embedding.weight.dtype, device=hashes.device
        )
        if indices.numel() == 0:
            return rows.float()
        self._lookup(self.embedding.weight, indices, rows)
        if self.fp8:
            scales = torch.empty(
                indices.shape, dtype=torch.bfloat16, device=hashes.device
            )
            self._lookup(self.embedding.weight_scale_inv, indices, scales, scale=True)
            return rows.float() * scales.float().unsqueeze(-1)
        return rows.float()


class FlashEngram(nn.Module):
    def __init__(self, vllm_config, layout, layer_id, prefix, *, ep_head=None):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        index = layout.layer_ids.index(layer_id)
        sizes = [p for order in layout.primes[index] for p in order]
        cpu_offload = get_engram_cpu_offload(
            getattr(vllm_config, "engram_config", None),
            additional_config=getattr(vllm_config, "additional_config", None),
        )
        dtype = None
        if vllm_config.load_config.load_format == "dummy":
            dtype = (
                torch.float8_e4m3fn if config.engram_fp8_embedding else torch.bfloat16
            )
        from .shared_engram import configured_spec

        shared = configured_spec(vllm_config, cpu_offload)
        self.multi_head_embedding = FlashEmbedding(
            sizes,
            layout.head_dim,
            dtype,
            cpu_offload,
            shared=(shared, layer_id) if shared is not None else None,
            ep_head=ep_head,
            heads_per_rank=2
            if (getattr(vllm_config, "additional_config", None) or {}).get(
                "hyv4_flash_engram_ep8"
            )
            else 1,
        )
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        local = (
            self.multi_head_embedding.head_end - self.multi_head_embedding.head_start
        )
        self.lookup_per_head_norms = nn.ModuleList(
            [nn.RMSNorm(layout.head_dim) for _ in range(local)]
        )
        self.value_proj = nn.Linear(local * layout.head_dim, self.hidden_size)
        self.key_projs = nn.ModuleList(
            [
                nn.Linear(local * layout.head_dim, self.hidden_size)
                for _ in range(self.hc_mult)
            ]
        )
        self.norm_key = nn.ModuleList(
            [nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)]
        )
        self.norm_query = nn.ModuleList(
            [nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)]
        )
        self.unified_pre_gamma = nn.Parameter(torch.empty(self.hidden_size))
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.empty(self.hidden_size)) for _ in range(self.hc_mult)]
        )
        self.total_width = len(sizes) * layout.head_dim
        self.start = self.multi_head_embedding.head_start * layout.head_dim
        self.stop = self.multi_head_embedding.head_end * layout.head_dim
        self.rank = get_tensor_model_parallel_rank()
        for projection in [self.value_proj, *self.key_projs]:
            set_weight_attrs(
                projection.weight, {"weight_loader": self._load_projection}
            )
            set_weight_attrs(projection.bias, {"weight_loader": self._load_bias})

    def _load_projection(self, parameter, value):
        if value.shape != (self.hidden_size, self.total_width):
            raise ValueError("Flash Engram projection weight shape mismatch")
        default_weight_loader(parameter, value[:, self.start : self.stop])

    def _load_bias(self, parameter, value):
        default_weight_loader(
            parameter, value if self.rank == 0 else torch.zeros_like(value)
        )

    def prepare_decode(self):
        # Only once after all four tables and all projection biases have loaded.
        self._packed = None
        if (self.hc_mult!=4 or self.hidden_size!=3072 or self.multi_head_embedding.tp_size!=1
                or len(self.lookup_per_head_norms)!=16):
            return
        layers=[*self.key_projs,self.value_proj]
        if any(p.weight.dtype!=torch.bfloat16 or p.weight.shape!=(3072,1536)
               or p.bias is None or p.bias.dtype!=torch.bfloat16 for p in layers):
            return
        with torch.no_grad():
            self._gamma_d8=torch.stack([v.weight for v in self.lookup_per_head_norms]).float().contiguous()
            self._pre_d8=self.unified_pre_gamma.float().contiguous()
            self._scales_d8=torch.stack(list(self.unified_per_hc_scales)).float().contiguous()
            if PACK_PROJ:
                self._d8_weight=torch.cat([p.weight for p in layers],dim=0)
                self._d8_bias=torch.cat([p.bias for p in layers],dim=0)
            from .eng114 import make_lut
            self._lut114=make_lut(self._gamma_d8.device)
            self._norms125=all(x.eps is None and x.weight.dtype==torch.bfloat16 for x in [*self.norm_key,*self.norm_query])
            if self._norms125:
                self._key125=torch.stack([x.weight for x in self.norm_key]).contiguous()
                self._query125=torch.stack([x.weight for x in self.norm_query]).contiguous()
            self._packed=True

    def forward(self, hidden, hashes, ep_rows=None):
        fast=(getattr(self,'_packed',False) and ep_rows is not None
              and hidden.dtype==torch.bfloat16 and ep_rows.dtype==torch.bfloat16
              and ep_rows.ndim==3 and ep_rows.shape[1:]==(16,96)
              and ep_rows.stride(1)==96 and ep_rows.stride(2)==1 and hashes.stride(-1)==1
              and ep_rows.device==self._gamma_d8.device and hashes.shape[1]==16)
        eps = torch.finfo(torch.float32).eps
        local = self.multi_head_embedding
        local_hashes = hashes[:, local.head_start : local.head_end]
        if fast and local_hashes.shape[1]==16 and local.tp_size==1:
            from .op125 import lookup125
            x=lookup125(ep_rows,local_hashes,self._gamma_d8)
        elif fast and FUSE_LOOKUP:
            x=_lookup_d8(ep_rows,local_hashes,self._gamma_d8)
        else:
            rows=self.multi_head_embedding(hashes) if ep_rows is None else ep_rows.float()
            gamma=self._gamma_d8 if fast else torch.stack([n.weight for n in self.lookup_per_head_norms]).float()
            x=rows.masked_fill(local_hashes.unsqueeze(-1)<0,0)
            x=(x*(x.square().mean(-1,keepdim=True)+eps).rsqrt()*gamma).to(hidden.dtype).flatten(1)
        parts=None
        if fast and PACK_PROJ:
            packed125=_packed_engram(x,self._d8_weight,self._d8_bias)
            parts=packed125.split(3072,-1)
            if local.tp_size==1 and self._norms125 and self.hc_mult==4:
                from .op125 import norm125
                from .eng114 import finish114
                dots=norm125(packed125,hidden,self._key125,self._query125)
                return finish114(hidden,dots[0],dots[1],dots[2],dots[3],hashes,
                                 parts[4],self._pre_d8,self._scales_d8,self._lut114)
        gates = []
        fuse114=fast and parts is not None and local.tp_size==1 and self.hc_mult==4
        for channel in range(self.hc_mult):
            key = parts[channel] if parts is not None else self.key_projs[channel](x)
            if local.tp_size > 1:
                key = tensor_model_parallel_all_reduce(key)
            gate = (
                self.norm_key[channel](key)
                * self.norm_query[channel](hidden[:, channel])
            ).sum(-1)
            if fuse114:
                gates.append(gate)
            else:
                gate = gate * self.hidden_size**-0.5
                gates.append((gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid())
        if fuse114:
            from .eng114 import finish114
            return finish114(hidden,gates[0],gates[1],gates[2],gates[3],hashes,
                             parts[4],self._pre_d8,self._scales_d8,self._lut114)
        gate = torch.stack(gates, dim=1)
        value = parts[-1] if parts is not None else self.value_proj(x)
        if local.tp_size > 1:
            value = tensor_model_parallel_all_reduce(value)
        value = value.float()
        signal = (
            (self._pre_d8 if fast else self.unified_pre_gamma.float())
            * value
            * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
        )
        scales = self._scales_d8 if fast else torch.stack(list(self.unified_per_hc_scales)).float()
        result = ((gate.float().unsqueeze(-1) + scales) * signal.unsqueeze(1)).to(
            hidden.dtype
        )
        return hidden + result.masked_fill((hashes < 0).all(-1)[:, None, None], 0)
