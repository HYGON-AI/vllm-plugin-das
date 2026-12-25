# SPDX-License-Identifier: Apache-2.0
"""Suffix-only EP8 MLS. Own one slot ring, reuse the C4 workspaces."""
import ctypes as ct
from pathlib import Path
import torch

class Mls:
    def __init__(self,group,path,cap=2048,*,compact=False):
        from deepgemm import mega
        props=torch.cuda.get_device_properties(torch.cuda.current_device())
        if (not Path(path).is_absolute() or not props.gcnArchName.startswith('gfx938')
                or group.size()!=8 or cap not in (2048,6144)):
            raise ValueError("expected gfx938 GLM54 EP8")
        self.cap=cap
        self.grid=props.multi_processor_count*4
        self.rank=group.rank()
        self.lib=ct.CDLL(path)
        ptr=ct.c_void_p
        self.lib.glm54_sizes.argtypes=[ct.c_int,ptr]
        self.lib.glm54_sizes.restype=None
        self.lib.glm54_ob.argtypes=[ptr]*9
        self.lib.glm54_mls.argtypes=[ptr]*9+[ct.c_int]*4+[ptr]
        sizes=(ct.c_uint64*4)()
        self.lib.glm54_sizes(cap,sizes)
        api=mega._C.w4a8_mls_layout_sizes(8,264,cap,8,6144,2048)
        if list(sizes)!=[api[k+'_bytes'] for k in ('uncached','combine','local','mailbox')]:
            raise RuntimeError("incompatible DeepGEMM workspace ABI")
        self.buf=mega.get_symm_buffer_for_mega_moe(group,264,cap,8,6144,2048,mode='w4a8',peer_memory_mode='ipc')
        self.local=self.buf._w4a8_mls.local_buffer
        self.compact=compact
        self.pending=None
        self.samples=[]
        if compact:
            # ABI of w4a8_mls_layout_sizes for this exact 2048-row build.
            # Preserve the entire header (IPC pointers, epoch and mailbox).
            # prepare_kernel resets dynamic counters on every launch. The
            # remaining local arrays have no live data between invocations.
            if cap!=2048 or sizes[2]!=1678244096 or self.local.numel()!=sizes[2]:
                raise ValueError("unexpected MLS local arena")
            self.ob=torch.empty(33*(4096*(3072+4)+6144*(1024+4)),
                                dtype=torch.int8,device=self.local.device)
        self.seen=set()
        print(f"GLM54_MLS rank={self.rank} capacity={cap} grid={self.grid} sizes={list(sizes)}",flush=True)

    def workspace(self):
        if not self.compact:
            raise RuntimeError("shared MLS arena disabled")
        size=49152*6144*2
        pool=self.local.view(torch.int8).flatten()[65536:]
        return pool[:size],pool[size:2*size].view(torch.bfloat16).view(49152,6144)

    def stage(self,packed,stream):
        # One outstanding layer. Both the previous MLS reader and the next
        # attention writer use the caller stream. Only OB uses this stream.
        if self.pending is not None:
            raise RuntimeError("unconsumed MLS weights")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.pending=(packed,self.repack(packed,None))

    def consume(self,packed,suffix):
        if self.pending is None:
            return self.repack(packed,suffix)
        src,dst=self.pending
        self.pending=None
        if src is not packed:
            raise RuntimeError("MLS layer mismatch")
        return dst

    def report(self,rows):
        if self.samples:
            def elapsed(i):
                return round(sum(t[i].elapsed_time(t[i+1]) for t in self.samples),3)
            print(f"GLM54_MLS timing rank={self.rank} rows={rows} "
                  f"layers={len(self.samples)} join_ms={elapsed(0)} kernel_ms={elapsed(1)}",flush=True)
            self.samples.clear()

    def repack(self,packed,suffix):
        a,b,sa,sb=packed
        if (a.shape!=(33,4096,3072) or b.shape!=(33,6144,1024) or sa.numel()!=33*4096 or sb.numel()!=33*6144
                or a.dtype!=torch.int8 or b.dtype!=torch.int8 or sa.dtype!=torch.float32 or sb.dtype!=torch.float32
                or not all(t.device==self.local.device and t.is_contiguous() for t in packed)):
            raise ValueError("invalid GLM54 HIPC tensors")
        def views(pool,w,s):
            raw=pool.view(torch.int8).flatten()
            n=w.numel()
            return raw[:n].view_as(w),raw[n:n+4*s.numel()].view(torch.float32).view_as(s)
        if self.compact:
            split=a.numel()+4*sa.numel()
            dst=(*views(self.ob[:split],a,sa),*views(self.ob[split:],b,sb))
        else:
            dst=(*views(suffix.scratch,a,sa),*views(suffix.replies,b,sb))
        if self.lib.glm54_ob(*(t.data_ptr() for t in (*packed,*dst)),torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("GLM54 HIPC -> MLS conversion failed")
        return dst

    def run(self,h,ids,wt,dst):
        m=len(h)
        if (m not in (2048,6144) or h.shape!=(m,6144) or ids.shape!=(m,8) or wt.shape!=ids.shape
                or (h.dtype,ids.dtype,wt.dtype)!=(torch.bfloat16,torch.int64,torch.float32)
                or not all(x.is_contiguous() and x.device==self.local.device for x in (h,ids,wt))):
            raise ValueError("invalid GLM54 MLS suffix")
        y=torch.empty_like(h)
        stream=torch.cuda.current_stream().cuda_stream
        for j in range(0,m,self.cap):
            tensors=(h[j:],ids[j:],wt[j:],*dst,y[j:],self.local)
            if self.lib.glm54_mls(*(x.data_ptr() for x in tensors),self.rank,min(m-j,self.cap),self.cap,self.grid,stream):
                raise RuntimeError("GLM54 MLS launch failed")
        if m not in self.seen:
            self.seen.add(m)
            print(f"GLM54_MLS launched rank={self.rank} rows={m}",flush=True)
        return y
