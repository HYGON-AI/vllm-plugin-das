# SPDX-License-Identifier: Apache-2.0
"""Static HIPC IPC shards for the native CP8/DP8 runner, with FP32 rank sums."""
import torch
import triton
import triton.language as tl
import torch.distributed as dist
import torch.nn.functional as F

from .. import glm54_ops as ops
from ..glm54_hipc import _pack8, _merge8, ct_quant
from ..glm54_placement import tables


def products(x, scale, live, packed, expected):
    import deepgemm as dg
    w1,w2,s1,s2=packed
    def mm(a,r,w,s):
        y=a.new_empty((len(a),a.size(1),w.size(1)),dtype=torch.bfloat16)
        dg.m_grouped_w4a8_gemm_nt_masked_hipc((a,r),(w,s),y,live,expected)
        return y
    up=mm(x,scale,w1,s1)
    a,r=ops.quant(up,swiglu=True,counts=live)
    return mm(a,r.unsqueeze(-1),w2,s2)


def local_moe(x,idx,weights,packed):
    # Aligned capacity, even for empty local experts. The source IDs are
    # distinct within each token, so an expert cannot receive more than m.
    m=len(x)
    e=len(packed[0])
    cap=((m+127)//128)*128
    q,r=ct_quant(x)
    a=q.new_empty(e,cap,6144)
    scale=r.new_empty(e,cap,1)
    live=x.new_zeros(e,dtype=torch.int32)
    rows=torch.empty_like(idx,dtype=torch.int32)
    _pack8[(m*8,)](q,r,idx,rows,live,a,scale,cap,e)
    down=products(a,scale,live,packed,max(1,(m+31)//32))
    out=x.new_empty(m,6144,dtype=torch.float32)
    _merge8[(m,24)](down,idx,rows,weights,out,cap,e,enable_fp_fusion=False)
    return out


@triton.jit
def _source_rows(Ranges, Source, Local, Rows, Width, E: tl.constexpr):
    # Within a source, transport order need not equal input order.
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    valid = i < Width * 64
    e = tl.load(Local + i, valid, -1)
    active = valid & (e >= 0) & (e < E)
    src = i // 8 // Width
    info = tl.load(Ranges + e * 8 + src, active, 0)
    off = info >> 32
    count = info & 0xffffffff
    j = tl.arange(0, 16)
    ix = off[:, None] + j[None, :]
    live = active[:, None] & (j[None, :] < count[:, None]) & (ix < 128)
    token = tl.load(Source + e[:, None] * 128 + ix, live, -1)
    row = tl.max(tl.where(token == (i // 8 % Width)[:, None], ix, -1), 1)
    tl.store(Rows + i, tl.where(active, row, 0), valid)


class StaticEP:
    def __init__(self,layers,layout,device,group,rank,use_ll):
        self.group,self.rank=group,rank
        self.e=len(layout[0])//8
        # One fixed physical owner per expert. Avoid double-counting replicas.
        for i,row in enumerate(layout,3):
            layer=layers[i]
            if len(layer["packed"][0])!=self.e:
                raise RuntimeError("IPC expert layout mismatch")
            layer["physical"]=tables(row,device)[0]
        self.ll=None
        if use_ll:
            import deep_ep
            size=deep_ep.Buffer.get_low_latency_rdma_size_hint(16,6144,8,self.e*8,num_topk=8)
            self.ll=deep_ep.Buffer(group,0,size,low_latency_mode=True,num_qps_per_rank=self.e)
        self.checked=set()

    @staticmethod
    def route(x,layer):
        scores=F.linear(x.float(),layer["router"]).sigmoid()
        ids=(scores+layer["bias"]).topk(8,-1).indices
        weights=scores.gather(1,ids)
        weights*=2.5/weights.sum(1,keepdim=True).clamp_min(1.e-20)
        return layer["physical"][ids],weights

    def ll_forward(self, h, ids, weights, local, packed):
        width = len(h)
        # In this DeepEP ABI handle[6][expert, source] is offset<<32 | count.
        # Restore the original Top8 order before FP32 rank reduction. The
        # native BF16 combine rounds the weighted sum one step too early.
        j = slice(self.rank * width, (self.rank + 1) * width)
        recv, cnt, handle, _, hook = self.ll.low_latency_dispatch(
            h, ids[j], weights[j], 16, 8*self.e, quant_type=0, quant_group_size=0,
            async_finish=False, return_recv_hook=True)
        hook()
        ranges = handle[6]
        if (recv.dtype != torch.bfloat16 or recv.shape != (self.e, 128, 6144)
                or ranges.dtype != torch.int64 or ranges.shape != (self.e, 8)):
            raise RuntimeError("incompatible DeepEP dispatch layout")
        q, r = ops.quant(recv, counts=cnt)
        if handle[0].shape != (self.e, 128) or not handle[0].is_contiguous() or not ranges.is_contiguous():
            raise RuntimeError("unexpected DeepEP source metadata")
        rows = torch.empty_like(local)
        _source_rows[(triton.cdiv(local.numel(), 128),)](ranges, handle[0], local, rows, width, self.e)
        torch._assert_async(((rows >= 0) & (rows < 128)).all(), "missing LL source token")
        down = products(q, r.unsqueeze(-1), cnt, packed, max(1, (width + 3)//4))
        partial = h.new_empty(8*width, 6144, dtype=torch.float32)
        _merge8[(8*width, 24)](down, local, rows.clamp_min_(0), weights, partial, 128, self.e, enable_fp_fusion=False)
        return partial

    def __call__(self,h,layer,valid,project,overlap):
        def shared():
            return project(project(h,layer["gate_up"]),layer["down"],swiglu=True)
        if "packed" not in layer:
            return shared()
        gathered=h.new_empty(8*len(h),6144)
        work=dist.all_gather_into_tensor(gathered,h.contiguous(),group=self.group,async_op=overlap)
        if overlap:
            common=shared()
            work.wait()
        x=gathered[:valid]
        ids,weights=self.route(x,layer)
        local=(ids-self.e*self.rank).int().contiguous()
        if self.ll is not None and overlap and len(h)<=16 and valid==8*len(h):
            partial = self.ll_forward(h, ids, weights, local, layer["packed"])
            if len(h) not in self.checked:
                ref = local_moe(x, local, weights, layer["packed"])
                bad = int((partial != ref).sum())
                print(f"GLM54 LL BF16 FP32 merge rank={self.rank} diff={bad}", flush=True)
                if bad:
                    raise RuntimeError("DeepEP FP32 merge mismatch")
                self.checked.add(len(h))
        else:
            partial = local_moe(x, local, weights, layer["packed"])
        padded=F.pad(partial,(0,0,0,len(gathered)-valid))
        routed=torch.empty_like(h,dtype=torch.float32)
        work=dist.reduce_scatter_tensor(routed,padded,group=self.group,async_op=True)
        if not overlap:
            common=shared()
        work.wait()
        return (common.float()+routed).bfloat16()
