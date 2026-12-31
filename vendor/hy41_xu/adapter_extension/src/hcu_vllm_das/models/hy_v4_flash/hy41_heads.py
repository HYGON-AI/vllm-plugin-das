# SPDX-License-Identifier: Apache-2.0
# Hy4.1 DFly 2.1 reference path for vLLM 0.33; no adaptive verification.
# See upstream vllm-project/vllm d9162342dbdaec8fca5f6dba70ec01c506fc1d9d
# vllm/models/hy_v4/nvidia/dfly.py and common/dfly_speculator.py.
import torch
from torch import nn
from torch.nn import functional as F
from .mixed_channel import qdq, FP8Channel
from .correction import encode
from .corr90b import correction_out
from .dfly90 import scaled128
from .dfly_arg60 import greedy as _d60
from .draft_qdq28 import select as _draft_roundtrip


class DraftFP8(FP8Channel):
    def process_weights_after_loading(self,layer):
        super().process_weights_after_loading(layer)
        from .draft111 import PICKS,PICKS40
        import os
        rule=PICKS.get(tuple(layer.weight.shape))
        layer._use111=(rule is not None and os.getenv("HY41_D111")=="1" and layer.weight.is_cuda)
        if layer._use111 and (rule[0]=='NN' or PICKS40[tuple(layer.weight.shape)][0]=='NN'):
            layer.register_buffer('_packed111',layer.weight.t().contiguous(),persistent=False)
    def apply(self, layer, x, bias=None):
        # draft_fp8_block_dfly has dynamic per-tensor activations.
        if x.is_cuda and x.dtype==torch.bfloat16 and x.ndim>=2 and x.shape[-1] in (1024,3072,8192,9216):
            y=_draft_roundtrip(x.contiguous())
            if getattr(layer,'_use111',False) and bias is None:
                from .draft111 import project111
                return project111(y,layer.weight,getattr(layer,'_packed111',None))
            return F.linear(y, layer.weight, bias)
        return F.linear(qdq(x.reshape(1, -1)).view_as(x), layer.weight, bias)


class DraftOutput(nn.Module):
    def __init__(self, cfg, weights):
        super().__init__()
        self.eps = cfg.rms_norm_eps
        d, r, m, v = (
            cfg.hidden_size,
            cfg.logit_correction_rank,
            cfg.logit_correction_intermediate_size,
            cfg.vocab_size,
        )

        def take(n, shape, dtype):
            if n not in weights:
                raise ValueError(f"Missing DFly tensor: {n}")
            t = weights.pop(n)
            if tuple(t.shape) != shape or t.dtype != dtype:
                raise ValueError((n, t.shape, t.dtype))
            return t

        def save(n, t):
            self.register_buffer(n, t.contiguous(), persistent=False)

        sw = take("lm_head.weight_scale", (v, 1), torch.float32)
        w = take("lm_head.weight", (v, d), torch.float8_e4m3fn)
        save("weight", (w.float() * sw).to(torch.bfloat16))
        import os
        self._use89 = os.getenv("HY41_D89")=="1" and (v,d)==(120832,3072)
        if self._use89:
            save("weight89",self.weight.t().contiguous())
        for name in ("hidden_norm", "embed_norm"):
            save(name, take("logit_correction." + name + ".weight", (d,), torch.bfloat16))
        save(
            "slots",
            take(
                "logit_correction.slot_scale", (cfg.logit_correction_num_slots,), torch.bfloat16
            ),
        )
        for key, out, inp in [
            ("gate", m, 2 * d),
            ("up", m, 2 * d),
            ("down", r, m),
            ("out", v, r),
        ]:
            name = "logit_correction." + key + "_proj.weight"
            words = take(name + "_packed", (out, inp // 8), torch.int32)
            scale = take(name + "_scale", (out, 1), torch.bfloat16)
            shape = take(name + "_shape", (2,), torch.int64)
            if shape.tolist() != [out, inp]:
                raise ValueError((name, shape))
            shifts = torch.arange(0, 32, 4, device=words.device, dtype=torch.int32)
            codes = ((words.unsqueeze(-1) >> shifts) & 15).reshape(out, inp) - 8
            save(key, (codes.float() * scale.float()).bfloat16())
        self._corr109 = (os.getenv("HY41_D109")=="1" and (v,d,m,r)==(120832,3072,3072,128))
        if self._corr109:
            from .corr109 import table
            save("merged109",torch.cat((self.gate,self.up),dim=0))
            save("lut109",table(self.gate.device))
        if weights:
            raise ValueError(list(weights))

    def project(self, h):
        x=qdq(h.contiguous(),128)
        if self._use89:
            from .head89 import project89
            return project89(x,self.weight,self.weight89)
        return F.linear(x,self.weight)

    def forward(self, h, prev, slot, logits=None, argplan=None, pre_norm=None, scaled=False):
        if logits is None:
            logits = self.project(h)

        def norm(a, w):
            return F.rms_norm(a, (a.shape[-1],), w, self.eps)

        hn = norm(h, self.hidden_norm) if pre_norm is None else pre_norm
        en=norm(prev,self.embed_norm)
        if (self._corr109 and hn.shape==(2,3072) and en.shape==hn.shape
                and hn.is_contiguous() and en.is_contiguous() and argplan is not None
                and hn.dtype==en.dtype==torch.bfloat16 and hn.is_cuda):
            from .corr109 import project
            low=project(hn,en,self.merged109,self.down,self.lut109)
        else:
            u = encode(torch.cat((hn,en), dim=-1))
            act = F.silu(F.linear(u, self.gate)) * F.linear(u, self.up)
            low = F.linear(encode(act), self.down)
        if scaled:
            low = scaled128(low,self.slots[slot])
        else:
            low = encode(low * self.slots[slot])
        delta = (correction_out(low, self.out) if argplan is not None
                 else F.linear(low, self.out))
        if argplan is not None:
            return _d60(logits, delta, *argplan)
        return (logits + delta).float()
