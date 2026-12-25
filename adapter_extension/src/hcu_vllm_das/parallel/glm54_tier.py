# SPDX-License-Identifier: Apache-2.0
"""A physical-slot keyed, write-through compressed KV mirror for PCP8.

The page table remains vLLM's. Reuse invalidates the old slot on commit.
A hot line has exactly one winner, even with collisions or duplicate reads.
No cross-stream access without wait_stream; one logical writer per layer.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _transfer(Host,Hot,Tags,Rows,Slab,Winner,Width:tl.constexpr,D:tl.constexpr,Write:tl.constexpr):
    i = tl.program_id(0)
    row = tl.load(Rows+i)
    c = tl.arange(0,1024)
    mask = c < D
    line = row % Width
    ptr = Slab+i*D+c
    if Write:
        v = tl.load(ptr,mask,0.)
        tl.store(Host+row*D+c,v,mask)
    else:
        if tl.load(Tags+line)==row:
            v = tl.load(Hot+line*D+c,mask,0.)
        else:
            v = tl.load(Host+row*D+c,mask,0.)
        tl.store(ptr,v,mask)
    tl.atomic_max(Winner+line,i)


@triton.jit
def _fill(Hot,Tags,Rows,Slab,Winner,Width:tl.constexpr,D:tl.constexpr):
    i=tl.program_id(0)
    row=tl.load(Rows+i)
    line=row%Width
    if tl.load(Winner+line)==i:
        c=tl.arange(0,1024)
        v=tl.load(Slab+i*D+c,c<D,0.)
        tl.store(Hot+line*D+c,v,c<D)
        tl.store(Tags+line,row)


class HostBank:
    def __init__(self, slots, hot):
        self.dim = hot.size(1)
        if (self.dim,hot.dtype) not in ((576,torch.bfloat16),(612,torch.uint8)):
            raise ValueError("invalid compressed KV format")
        assert hot.is_contiguous() and hot.ndim==2 and len(hot)>0
        self.host=torch.empty((slots,self.dim),dtype=hot.dtype,device='cpu',pin_memory=True)
        self.hot=hot
        self.tags=hot.new_full((len(hot),),-1,dtype=torch.long)
        self.winner=hot.new_empty((len(hot),),dtype=torch.int32)

    def _access(self,rows,x,write):
        if not len(rows):return
        if (not rows.is_contiguous() or rows.dtype!=torch.long or not x.is_contiguous()
                or x.dtype!=self.hot.dtype or x.shape!=(len(rows),self.dim)
                or rows.device!=self.hot.device or x.device!=self.hot.device):
            raise ValueError("GLM54 invalid tiered KV access")
        torch._assert_async(((rows>=0)&(rows<len(self.host))).all(),"GLM54 KV address outside cache")
        self.winner.fill_(-1)
        _transfer[(len(rows),)](self.host,self.hot,self.tags,rows,x,self.winner,len(self.hot),self.dim,write)
        _fill[(len(rows),)](self.hot,self.tags,rows,x,self.winner,len(self.hot),self.dim)

    def commit(self,rows,values):
        # Only vLLM's unpadded, unique global writes can reach this method.
        self._access(rows,values,True)

    def read(self,rows):
        rows=rows.contiguous()
        out=self.hot.new_empty((len(rows),self.dim))
        self._access(rows,out,False)
        return out


class StreamedBanks:
    def __init__(self, slabs, index_slots, fp8=False):
        free=[x for i,x in enumerate(slabs) if i not in index_slots]
        if len(free)<53:
            raise ValueError("too few non-index slabs for GLM54")
        self.stream=torch.cuda.Stream(device=slabs[0].device)
        self.layers=[]
        dim = 612 if fp8 else 576
        for i in range(106):
            flat=free[i//2].view(-1)
            if fp8:
                flat=flat.view(torch.uint8)
            count=flat.numel()//(dim*2)
            hot=flat.narrow(0,(i%2)*count*dim,count*dim).view(count,dim)
            self.layers.append(HostBank(len(slabs[0]),hot))

    def prefetch(self,slot,rows):
        # Stage an independent tile on the auxiliary stream. The next call
        # reuses only tags/hot storage, never a returned tile.
        with torch.cuda.stream(self.stream):
            data=self.layers[slot].read(rows)
            rows.record_stream(self.stream)
            event=self.stream.record_event()
        return data,event

    def tiles(self,slot,parts):
        self.stream.wait_stream(torch.cuda.current_stream())
        parts=iter(parts)
        first=next(parts,None)
        if first is None:return
        pending=self.prefetch(slot,first)
        for rows in parts:
            data,done=pending
            pending=self.prefetch(slot,rows)
            done.wait()
            data.record_stream(torch.cuda.current_stream())
            yield data
        data,done=pending
        done.wait()
        data.record_stream(torch.cuda.current_stream())
        yield data
