# SPDX-License-Identifier: Apache-2.0
"""Packed CT INT4 weights and token-INT8 activations for DSV4.1 MegaMoE."""
import os
from functools import cache, wraps
from inspect import signature

import torch

from hcu_adapter.bridges.vllm_dsv41.replay import trim_replay_moe_padding

from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_int8 import (
    CompressedTensorsW4A8Int8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt4Static, kInt8DynamicTokenSym
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton
from triton.language.extra import libdevice

from ..dsv41 import humming_backend as humming
from ..dsv41.profile_worker import local_token_bound
from ..quantization.ct_w4a8_weights import PackedCTWeights, convert_ct_int4_to_hipc_bytes_
from .dsv41_megamoe import (
    DSV41MegaMoEMethodMixin, MegaExperts, MegaKernel, MegaPrepare, _layer_buffer,
)


@cache
def native_w4a8_provider(*, hang_fix=False):
    from deepgemm import mega

    native = getattr(mega, "_C", None)
    for name in ("w4a8_mega_moe", "get_symm_buffer_size_for_w4a8_mega_moe"):
        if not callable(getattr(native, name, None)):
            raise RuntimeError(f"DeepGEMM W4A8 MegaMoE requires deepgemm.mega._C.{name}")

    calls = [
        ("get_symm_buffer_for_mega_moe", 6, {"quant_mode": "w4a8"}),
        ("fp8_mega_moe", 4, {"mode": "w4a8", "activation_clamp": 10.0}),
        ("tile256_gate_up", 1, {}),
    ]
    if hang_fix:
        for name in ("w4a8_mega_moe_hang_fix", "mega_moe_preprocess_int8"):
            if not callable(getattr(native, name, None)):
                raise RuntimeError(
                    f"W4A8_HANG_FIX=1 requires an installed DeepGEMM wheel with {name}"
                )
        calls.append(("mega_moe_preprocess", 5, {"mode": "w4a8"}))

    for name, num_args, kwargs in calls:
        fn = getattr(mega, name, None)
        if not callable(fn):
            raise RuntimeError(f"DeepGEMM W4A8 MegaMoE requires deepgemm.mega.{name}")
        try:
            signature(fn).bind(*([None] * num_args), **kwargs)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"Incompatible DeepGEMM W4A8 interface: {name}") from error
    return mega


def _use_hang_fix(moe):
    override = os.getenv("W4A8_HANG_FIX")
    if override is not None:
        if override not in ("0", "1"):
            raise ValueError("W4A8_HANG_FIX must be 0 or 1")
        return override == "1"

    # Match DeepGEMM's symmetric buffer policy before sizing the workspace.
    # Older wheels only support explicit opt-in. Use physical experts for EPLB.
    select = getattr(native_w4a8_provider(hang_fix=False), "w4a8_hang_fix_enabled_for_config", None)
    if select is None:
        return False
    return select(
        num_experts=moe.num_experts,
        num_topk=moe.experts_per_token,
        hidden=moe.hidden_dim,
        intermediate_hidden=moe.intermediate_size_per_partition,
        num_ranks=moe.ep_size,
    )


def _native_w4a8_scales(mega, gate_up, down):
    # The DeepGEMM scale cache reads Tensor._version on older builds.
    with torch.inference_mode(False):
        gate_up = mega.tile256_gate_up(gate_up)
        if down.is_inference():
            down = down.clone()
    return gate_up, down


def _prepack_mls(repack, p1, s1, p2, s2):
    # DeepGEMM's 3D HIPC fallback has a four-entry cache. Retain the exact
    # 5D launch format in checkpoint storage instead of repacking every step.
    w13, scale13, w2, scale2 = repack(p1, s1, p2, s2)

    # Validate both layouts before overwriting either checkpoint buffer.
    for storage, packed in ((p1, w13), (p2, w2)):
        if (packed.ndim != 5 or packed.device != storage.device
                or not packed.is_contiguous() or packed.nbytes != storage.nbytes):
            raise RuntimeError("Unexpected W4A8 MLS packed weight layout")
    gate_up = p1.view(w13.dtype).view_as(w13)
    down = p2.view(w2.dtype).view_as(w2)
    return gate_up.copy_(w13), scale13, down.copy_(w2), scale2


def pack_ct_hipc(words):
    from deepgemm import pack_w4a8_moe_hipc_weight

    return pack_w4a8_moe_hipc_weight(convert_ct_int4_to_hipc_bytes_(words))


def _stage_lightop(buf, x, ids, weights):
    from lightop.quant import per_token_quant_int8

    rows = x.shape[0]
    quantized, scales = per_token_quant_int8(x.contiguous())
    buf.x[:rows].copy_(quantized)
    buf.x_sf[:rows].copy_(scales.reshape(-1))
    buf.topk_idx[:rows].copy_(ids)
    buf.topk_weights[:rows].copy_(weights)


@triton.jit
def _stage_native_w4a8_kernel(
    x, ids, weights, quantized, scales, output_ids, output_weights,
    hidden: tl.constexpr, topk: tl.constexpr, hidden_block: tl.constexpr,
    topk_block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, hidden_block)
    offsets = row * hidden + col
    values = tl.load(x + offsets, col < hidden, other=0).to(tl.float32)
    # Match LightOp's symmetric token quantizer, including zero-row handling.
    absmax = tl.maximum(tl.max(tl.abs(values), 0), 1e-10)
    q = libdevice.nearbyint(values * (127 / absmax)).to(tl.int8)
    tl.store(quantized + offsets, q, col < hidden)
    tl.store(scales + row, absmax / 127)

    slot = tl.arange(0, topk_block)
    route = row * topk + slot
    tl.store(output_ids + route, tl.load(ids + route, slot < topk, other=0), slot < topk)
    tl.store(
        output_weights + route,
        tl.load(weights + route, slot < topk, other=0),
        slot < topk,
    )


def stage_ct_w4a8(buf, x, ids, weights):
    rows, hidden = x.shape
    topk = ids.shape[-1]
    # The native provider exposes contiguous token, scale and route buffers.
    if not (x.is_cuda and x.is_contiguous() and ids.is_contiguous()
            and weights.is_contiguous()):
        _stage_lightop(buf, x, ids, weights)
        return
    _stage_native_w4a8_kernel[(rows,)](
        x, ids, weights, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
        hidden, topk, triton.next_power_of_2(hidden), triton.next_power_of_2(topk),
        num_warps=8, num_stages=1,
    )


class _W4A8MegaTile(MegaExperts):
    def __init__(self, moe, quant, buffer, l1, l2, mega, *, hang_fix):
        super().__init__(moe, quant, buffer, l1, l2, mega)
        self.stage_empty = hang_fix

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return (weight_key, activation_key) == (kInt4Static, kInt8DynamicTokenSym)

    def stage(self, x, ids, weights):
        if self.stage_empty:
            # Preprocessing acquires the next DeepGEMM workspace even for an empty rank.
            self.mega.mega_moe_preprocess(
                x.contiguous(), ids.to(torch.int64).contiguous(),
                weights.float().contiguous(), self.buffer, x.shape[0], mode="w4a8",
            )
        else:
            stage_ct_w4a8(self.buffer, x, ids, weights)

    def launch(self, output):
        self.mega.fp8_mega_moe(
            output, self.l1, self.l2, self.buffer, mode="w4a8",
            activation_clamp=self.quant_config.gemm1_clamp_limit,
        )


class W4A8MegaExperts(_W4A8MegaTile):
    short_tile = None
    descriptorless_extent = 0

    def run(self, output, x, ids, weights):
        # Core pads PCP inputs to the largest rank. Profile/replay may carry a
        # full scheduler batch, while ordinary prefills fit in one local tile.
        # Use the common descriptor even on ranks with fewer (or zero) rows.
        extent = x.shape[0]
        context = get_forward_context() if is_forward_context_available() else None
        desc = context.batch_descriptor if context is not None else None
        if desc is not None:
            extent = desc.num_tokens
        elif self.descriptorless_extent:
            # Without a descriptor the old single-launch bound still applies.
            # All ranks must run the same number of collectives, even empty ones.
            extent = self.descriptorless_extent
        if extent < x.shape[0]:
            raise ValueError("PCP batch descriptor is smaller than the W4A8 input")
        if context is not None and desc is not None:
            output, x, ids, weights = trim_replay_moe_padding(context, output, x, ids, weights)
        if (desc is not None and self.short_tile is not None
                and extent <= self.short_tile.buffer.num_max_tokens_per_rank):
            return self.short_tile.run(output, x, ids, weights)
        cap = self.buffer.num_max_tokens_per_rank
        if extent <= cap:
            return super().run(output, x, ids, weights)
        if desc is None and not self.descriptorless_extent:
            raise ValueError("Oversize PCP batches require a common batch descriptor")
        for start in range(0, max(1, extent), cap):
            tile = slice(start, start + cap)
            super().run(output[tile], x[tile], ids[tile], weights[tile])


class _HummingExperts(W4A8MegaExperts):
    def run(self, output, x, ids, weights):
        ctx = get_forward_context() if is_forward_context_available() else None
        desc = ctx.batch_descriptor if ctx is not None else None
        extent = None
        if desc is not None:
            extent = desc.num_tokens
            if extent < x.shape[0]:
                raise ValueError("PCP batch descriptor is smaller than the W4A8 input")
            output, x, ids, weights = trim_replay_moe_padding(ctx, output, x, ids, weights)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Humming MegaMoE requires eager execution")
        # PrefillPlan.forward splits the common extent at spec.capacity, even
        # for ranks with no rows in the last chunk. Without a descriptor the
        # plan reduces the maximum itself. Never chunk by the local row count.
        self.buffer.forward(None, None, ids, weights, self.l1, self.l2,
                            x_bf16=x, out=output, routed_scale=1.0,
                            activation_limit=10.0, global_max_tokens=extent)


def _humming_plan(ep, device, spec, pool_cls, *, decode=False):
    key = "_hcu_humming_decode_plan" if decode else "_hcu_humming_plan"
    with torch.inference_mode(False), torch.cuda.device(device):
        if not hasattr(ep, key):
            pool = pool_cls(ep.device_group, device, control_group=ep.cpu_group)
            try:
                plan = pool.get_decode_plan(spec) if decode else pool.get_prefill_plan(spec)
            except BaseException:
                pool.close(collective=False)
                raise
            old_destroy = ep.destroy

            def destroy():
                try:
                    pool.close()
                finally:
                    old_destroy()

            ep.destroy = destroy
            setattr(ep, key, plan)
        plan = getattr(ep, key)
        if decode and (plan.spec != spec or plan.device != device):
            raise RuntimeError("Humming Decode EP group already owns an incompatible plan")
        return plan


def _prepare_humming(ep, provider, layer, selection, *, decode=False):
    spec, pool_cls, pack, check = provider

    def packed(weight, scale, n, k):
        # Providers may write their inputs before a peer vetoes the pack.
        data = pack(weight.detach().clone(memory_format=torch.contiguous_format))
        sf = scale.detach().to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
        check(spec, data, sf, n, k, weight.device)
        return data, sf

    reason = None
    recoverable = True
    try:
        l1 = packed(layer.w13_weight_packed, layer.w13_weight_scale, 4608, 5120)
        l2 = packed(layer.w2_weight_packed, layer.w2_weight_scale, 5120, 2304)
    except Exception as exc:
        # Even unexpected local failures must reach the same CPU collective.
        recoverable = isinstance(exc, (ImportError, OSError, RuntimeError, TypeError, ValueError))
        reason = f"{type(exc).__name__}: {exc}"

    # Packed copies are still temporary. If one local pack fails, all peers
    # can safely discard them and pack the original CT weights for DeepGEMM.
    votes = [None] * ep.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(votes, (selection, reason, recoverable), group=ep.cpu_group)
    # A recoverable failure on an earlier rank must not mask a fatal one.
    for rank, (_, error, can_fallback) in enumerate(votes):
        if not can_fallback:
            raise RuntimeError(f"Humming MegaMoE packing failed on EP rank {rank}: {error}")
    use, reason = humming.agree([(mode, error) for mode, error, _ in votes])
    if not use:
        if ep.rank_in_group == 0:
            init_logger(f"vllm.{__name__}").warning("Humming MegaMoE pack fallback: %s", reason)
        return None
    # No rank-local fallback after the first IPC collective.
    args = ep, layer.w13_weight_packed.device, spec, pool_cls
    plan = _humming_plan(*args, decode=decode)
    return plan, l1, l2


class _MegaMoEPackedParameters(PackedCTWeights):
    """Track successful native loads into the local physical expert slots."""

    _projections = {"w1": "gate", "w3": "up", "w2": "down"}

    _shard_error = None

    def __init__(self, layer, num_experts, hidden_size, intermediate_size, weight_loader,
                 *, check_shard_shapes=False):
        super().__init__(layer, num_experts, hidden_size, intermediate_size, weight_loader)
        self._check_shard_shapes = check_shard_shapes
        fields = ("weight_packed", "weight_scale")
        self._missing = {
            (slot, shard, field)
            for slot in range(num_experts) for shard in self._projections for field in fields
        }
        for stem in ("w13", "w2"):
            for field in fields:
                param = getattr(layer, f"{stem}_{field}")
                param.weight_loader = self._track_load(param.weight_loader, field)

    def _valid_shard_shape(self, weight, shard, field, expert_id):
        # TP1 Decode has no padding. Core can otherwise narrow the destination
        # and report a successful load even when some rows were never written.
        experts, hidden, intermediate = self.shape
        n, k = (hidden, intermediate) if shard == "w2" else (intermediate, hidden)
        expected = (n, k // 8 if field == "weight_packed" else 1)
        if weight.ndim == 3:
            expected = (experts, *expected)
        if weight.shape == expected:
            return True

        # Defer the failure to require_complete so every peer reaches the
        # load vote. A non-local shard is the owning rank's responsibility.
        slot = self.layer.expert_map_manager.map_global_to_local(expert_id)
        if slot >= 0 and self._shard_error is None:
            target = "local expert batch" if weight.ndim == 3 else f"local expert {slot}"
            self._shard_error = (
                f"{target}, projection {self._projections[shard]}, {field}: "
                f"expected {expected}, got {tuple(weight.shape)}"
            )
        return False

    def _track_load(self, loader, field):
        # Static EPLB unwraps the native owner for validation, then calls this
        # wrapper for each physical replica. Preserve the bound loader signature.
        @wraps(loader)
        def load(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            if (self._check_shard_shapes and self.state == "loaded" and shard_id in self._projections
                    and not self._valid_shard_shape(loaded_weight, shard_id, field, expert_id)):
                return False if return_success else None
            success = loader(param, loaded_weight, weight_name, shard_id, expert_id,
                             return_success=True)
            if success:
                if loaded_weight.ndim == 3:
                    # RoutedExperts writes the full leading expert axis in this case.
                    if loaded_weight.shape[0] != self.shape[0]:
                        raise ValueError("Expected a full batch of local W4A8 expert shards")
                    for slot in range(self.shape[0]):
                        self._missing.discard((slot, shard_id, field))
                else:
                    slot = self.layer.expert_map_manager.map_global_to_local(expert_id)
                    self._missing.discard((slot, shard_id, field))
            return success if return_success else None

        return load

    def require_complete(self, prefix):
        if self._shard_error is not None:
            raise RuntimeError(f"Invalid W4A8 checkpoint for {prefix}: {self._shard_error}")
        if self._missing:
            slot, shard, field = min(self._missing)
            raise RuntimeError(
                f"Incomplete W4A8 checkpoint for {prefix}: local expert {slot}, "
                f"projection {self._projections[shard]}, missing {field} "
                f"({len(self._missing)} missing shards in this layer)"
            )


def validate_weight_shapes(layer, hidden, intermediate, *, num_experts=None):
    for stem, shape in (("w13", (intermediate, hidden)), ("w2", (hidden, intermediate))):
        meta = getattr(layer, f"{stem}_weight_shape")
        count = num_experts if num_experts is not None else meta.size(0)
        if not torch.equal(meta, meta.new_tensor(shape).expand(count, 2)):
            raise ValueError(f"Unexpected DSV4.1 checkpoint expert weight_shape for {stem}")


class HcuDSV41W4A8MegaMoEMethod(DSV41MegaMoEMethodMixin, CompressedTensorsW4A8Int8MoEMethod):
    supports_static_eplb = True
    supports_swa_bounded_replay = True
    supports_dspark = True

    descriptorless_extent = 0
    short_capacity = 256

    def _buffer_capacity(self, config, moe):
        self._humming_config = config
        self.hang_fix = _use_hang_fix(moe)
        sched = config.scheduler_config
        capacity = min(moe.max_num_tokens, local_token_bound(
            sched.max_num_batched_tokens, sched.max_num_seqs, moe.pcp_size))
        device_config = getattr(config, "device_config", None)
        if (moe.pcp_size == 8 and getattr(config.model_config, "enforce_eager", False)
                and device_config is not None):
            from ..fp4_workspace import uses_bounded_workspace

            if uses_bounded_workspace(device_config.device):
                # Preserve the original aligned maximum for descriptorless
                # collectives when a bounded worker splits the dispatch.
                alignment = 128 * moe.pcp_size
                tiles = (sched.max_num_batched_tokens + alignment - 1) // alignment
                capacity = min(capacity, tiles * 128)
                if self.hang_fix:
                    self.short_capacity = 0
                    if capacity > 2048:
                        self.descriptorless_extent = capacity
                        capacity = 2048
                return capacity
        return capacity

    def __init__(self, weight_quant, input_quant, moe, prefix):
        super().__init__(weight_quant, input_quant, moe, prefix)
        self.mega = native_w4a8_provider(hang_fix=self.hang_fix)
        self.experts_cls = W4A8MegaExperts

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        self._packed = _MegaMoEPackedParameters(
            layer, num_experts, hidden_size, intermediate_size_per_partition,
            extra_weight_attrs.get("weight_loader"))
        extra = {k: v for k, v in extra_weight_attrs.items()
                 if k not in ("weight_loader", "is_transposed", "quant_method")}
        for param in layer.parameters(recurse=False):
            set_weight_attrs(param, extra)

    def get_fused_moe_quant_config(self, layer):
        return FusedMoEQuantConfig.make(
            torch.int8, weight_dtype="int4", per_act_token_quant=True, per_out_ch_quant=True,
            w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
            gemm1_clamp_limit=layer.swiglu_limit)

    def _humming_vote(self, layer, ep):
        mode = humming.mode("MEGAMOE")
        if mode == "native":
            return (mode, None), None
        moe = self.moe
        device = layer.w13_weight_packed.device
        if ((moe.pcp_size, moe.num_experts, moe.experts_per_token, moe.hidden_dim,
             moe.intermediate_size_per_partition) != (8, 448, 6, 5120, 2304)
                or layer.w13_weight_packed.shape != (56, 4608, 640)
                or layer.w2_weight_packed.shape != (56, 5120, 288)
                or layer.w13_weight_scale.shape != (56, 4608, 1)
                or layer.w2_weight_scale.shape != (56, 5120, 1)
                or device.type != "cuda" or layer.w2_weight_packed.device != device
                or layer.w13_weight_scale.device != device or layer.w2_weight_scale.device != device
                or layer.w13_weight_packed.dtype != torch.int32 or layer.w2_weight_packed.dtype != torch.int32
                or layer.w13_weight_scale.dtype != torch.float32 or layer.w2_weight_scale.dtype != torch.float32):
            return (mode, "requires 1214 W4A8 EP8, 56 resident experts per rank"), None
        provider, reason = humming.probe(
            self._humming_config, device, lambda: humming.probe_mega(device), ep=ep)
        return (mode, reason), provider

    def _validate_ep_workspace_policy(self, ep, layer):
        # Capacity and the short tile determine both buffer allocation order
        # and forward collective counts. Check on the CPU group before packing
        # this layer, even when it will reuse buffers from an earlier layer.
        # A local checkpoint or configuration error must not strand peers
        # in this gather or let them proceed to packing and IPC.
        vote = provider = None
        try:
            self._validate_local_weights(ep, layer)
            policy = (self.buffer_capacity, self.short_capacity,
                      self.descriptorless_extent, self.hang_fix)
            if type(self) is HcuDSV41W4A8MegaMoEMethod and ep.world_size == 8:
                vote, provider = self._humming_vote(layer, ep)
            proposal = (policy, vote, None)
        except Exception as exc:
            proposal = (None, None, f"{type(exc).__name__}: {exc}")
        proposals = [None] * ep.world_size
        with torch.inference_mode(False):
            torch.distributed.all_gather_object(proposals, proposal, group=ep.cpu_group)
        policies, votes, errors = zip(*proposals)
        for rank, error in enumerate(errors):
            if error is not None:
                raise RuntimeError(f"DSV4.1 W4A8 MegaMoE validation failed on EP rank {rank}: {error}")
        if any(peer != policies[0] for peer in policies):
            raise RuntimeError(
                "DSV4.1 W4A8 MegaMoE workspace policy differs across EP ranks "
                f"(main capacity, short capacity, descriptorless extent, hang fix): {policies}"
            )
        if all(peer is None for peer in votes):
            return None
        if any(peer is None for peer in votes):
            raise RuntimeError("MegaMoE backend eligibility differs across EP ranks")
        use, reason = humming.agree(votes)
        if use:
            return provider, vote[0]
        if ep.rank_in_group == 0:
            init_logger(f"vllm.{__name__}").info_once(
                "Humming MegaMoE: native DeepGEMM (%s)", reason)
        return None

    def _validate_local_weights(self, ep, layer):
        if self._processed:
            raise RuntimeError("MegaMoE packed weights cannot be postprocessed twice")
        if self._packed.state != "loaded":
            raise RuntimeError(
                f"Cannot pack W4A8 MegaMoE weights: expected loaded state, got {self._packed.state!r}"
            )
        self._packed.require_complete(self._prefix)
        if (layer.apply_router_weight_on_input or layer.expert_map_manager.num_fused_shared_experts
                or layer.swiglu_limit != 10.0):
            raise ValueError("DSV4.1 W4A8 requires separate shared experts, output routing and clamp=10")
        if ep.world_size != self.moe.ep_size:
            raise ValueError("MegaMoE EP group differs from expert placement")
        h, i = self.moe.hidden_dim, self.moe.intermediate_size_per_partition
        validate_weight_shapes(layer, h, i)

    @torch.inference_mode()
    def _process_weights(self, layer):
        ep = get_ep_group()
        candidate = self._validate_ep_workspace_policy(ep, layer)
        h = self.moe.hidden_dim
        self._packed.state = "packing"
        w1, w2 = layer.w13_weight_packed, layer.w2_weight_packed
        if candidate is not None:
            provider, selection = candidate
            prepared = _prepare_humming(ep, provider, layer, selection)
            if prepared is not None:
                plan, l1, l2 = prepared
                # Keep registered parameter shapes without storing two model copies.
                w1.data = l1[0].view(torch.int8).view(w1.data.view(torch.int8).shape)
                w2.data = l2[0].view(torch.int8).view(w2.data.view(torch.int8).shape)
                quant = self.get_fused_moe_quant_config(layer)
                self.moe_quant_config = quant
                experts = _HummingExperts(self.moe, quant, plan, l1, l2, None, hang_fix=False)
                self.moe_kernel = MegaKernel(MegaPrepare(), experts)
                self._packed.state = "ready"
                self._processed = True
                if ep.rank_in_group == 0:
                    init_logger(f"vllm.{__name__}").info_once(
                        "Humming MegaMoE ready: EP8 W4A8 PrefillPlan capacity=4096")
                return
        # Repack each local expert in checkpoint storage.
        p1, p2 = w1.data.view(torch.int8), w2.data.view(torch.int8)
        s1 = layer.w13_weight_scale.data.squeeze(-1)
        s2 = layer.w2_weight_scale.data.squeeze(-1)
        for idx in range(w1.shape[0]):
            row = slice(idx, idx + 1)
            gate_up = self.mega.tile256_gate_up(w1[row])
            p1[row].copy_(pack_ct_hipc(gate_up))
            p2[row].copy_(pack_ct_hipc(w2[row]))
        s1, s2 = _native_w4a8_scales(self.mega, s1, s2)
        # DeepGEMM consumes per-channel scales in the same gate/up layout.
        # Keep the registered parameters used by Core's native CT W4A8 apply.
        w1.data, w2.data = p1, p2
        quant = self.get_fused_moe_quant_config(layer)
        self.moe_quant_config = quant
        with _layer_buffer(ep, self.mega, w1.device, self.moe, self.buffer_capacity, "w4a8") as buf:
            # A separate short buffer can use a different DeepGEMM layout.
            repack = getattr(getattr(self.mega, "_C", None), "w4a8_mls_repack_weights", None)
            if (not self.short_capacity and self.moe.pcp_size == 8
                    and getattr(buf, "_w4a8_mls", None) is not None and callable(repack)):
                p1, s1, p2, s2 = _prepack_mls(repack, p1, s1, p2, s2)
                init_logger(f"vllm.{__name__}").info_once(
                    "HCU DSV4.1 PCP8 W4A8 MLS weights prepacked in checkpoint storage")
            experts = self.experts_cls(
                self.moe, quant, buf, (p1, s1), (p2, s2), self.mega, hang_fix=self.hang_fix,
            )
            experts.descriptorless_extent = self.descriptorless_extent
            # On memory-bounded hang-fix workers the main slot pair can also
            # serve replay. Other configurations retain their short workspace.
            if 0 < self.short_capacity < self.buffer_capacity:
                with _layer_buffer(ep, self.mega, w1.device, self.moe, self.short_capacity, "w4a8") as short:
                    tile = _W4A8MegaTile(
                        self.moe, quant, short, (p1, s1), (p2, s2), self.mega, hang_fix=self.hang_fix,
                    )
                    if not getattr(short, "_hcu_workspace_ready", False):
                        empty = torch.empty((0, h), dtype=torch.bfloat16, device=w1.device)
                        routes = (0, self.moe.experts_per_token)
                        tile.run(
                            torch.empty_like(empty), empty,
                            empty.new_empty(routes, dtype=torch.int64),
                            empty.new_empty(routes, dtype=torch.float32),
                        )
                        short._hcu_workspace_ready = True
                    experts.short_tile = tile
            self.moe_kernel = MegaKernel(MegaPrepare(), experts)
            self._packed.state = "ready"
            self._processed = True
        if ep.rank_in_group == 0:
            init_logger(f"vllm.{__name__}").info_once(
                "HCU DSV4.1 W4A8 MegaMoE ready: provider=%s local_experts=%d capacity=%d hang_fix=%s",
                self.mega.__file__, w1.shape[0], buf.num_max_tokens_per_rank, self.hang_fix)


class HcuDSV41PCP4W4A8MegaMoEMethod(HcuDSV41W4A8MegaMoEMethod):
    pcp_size = 4
