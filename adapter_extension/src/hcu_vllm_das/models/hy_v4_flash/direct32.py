# SPDX-License-Identifier: Apache-2.0
"""Direct Q projection for unpadded SWA prefill only."""

import torch
from vllm.models.hy_v4_flash.amd.attention import HYV4FlashMLAAttention
from hcu_vllm_das.environment import fp8_fusions_enabled


def eligible(layer, q, meta, out):
    if not (
        meta is not None
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[1:] == (16, 256)
        and 1024 <= q.shape[0] <= 8192
        and q.is_contiguous()
        and q.shape[0] == meta.num_actual_tokens
        and meta.num_prefills
        and out.shape == (q.shape[0], 4096)
        and out.dtype == q.dtype
        and out.is_contiguous()
        and out.device == q.device
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
    ):
        return False
    a = layer.impl
    if not (
        a.is_sparse
        and getattr(a, "_hcu_fp8_grouped_batch", False)
        and getattr(a, "_hcu_query_concat_device", None) == q.device
        and not getattr(a, "_hcu_use_resident_hisparse", True)
        and layer.hisparse_cache is None
        and not layer.use_pcp
        and a.dcp_world_size == 1
        and not a.supports_quant_query_input
        and layer.kv_cache_dtype == "fp8_ds_mla"
        and layer.q_pad_num_heads is None
        and layer.num_heads == 16
        and (
            layer.qk_nope_head_dim,
            layer.qk_rope_head_dim,
            layer.kv_lora_rank,
            layer.v_head_dim,
        )
        == (192, 64, 512, 256)
        and not layer.is_aiter_triton_fp4_bmm_enabled
        and not layer.is_aiter_triton_fp8_bmm_enabled
        and not layer.is_amx_bmm_enabled
        and fp8_fusions_enabled()
        and not layer._use_sparse_mha(meta)
    ):
        return False
    if torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] != "gfx936":
        return False
    w = layer.W_UK_T
    return (
        w.dtype == q.dtype
        and w.device == q.device
        and w.shape == (16, 192, 512)
        and w.stride(-1) == 1
    )


class DirectSWA(HYV4FlashMLAAttention):
    _direct_prefills = 0

    def forward_impl(
        self, q, k_c_normed, k_pe, kv_cache, attn_metadata, output, *args, **kwargs
    ):
        if (
            args
            or any(v is not None for v in kwargs.values())
            or not 1024 <= q.shape[0] <= 8192
            or not eligible(self, q, attn_metadata, output)
        ):
            return super().forward_impl(
                q, k_c_normed, k_pe, kv_cache, attn_metadata, output, *args, **kwargs
            )
        # Fresh storage. Never alias a workspace repurposed by the reader.
        query = q.new_empty((len(q), 16, 576))
        torch.bmm(
            q[:, :, :192].transpose(0, 1),
            self.W_UK_T,
            out=query[:, :, :512].transpose(0, 1),
        )
        query[:, :, 512:].copy_(q[:, :, 192:])
        y, _ = self.impl.forward_mqa(query, kv_cache, attn_metadata, self)
        self._v_up_proj(y, out=output)
        self._direct_prefills += 1
        return output
