"""Experimental HT local sum. Preserve slot order, guard invalid slots even if stale storage contains NaNs."""
import triton
import triton.language as tl

@triton.jit
def _ht_sum(X, Id, Out, WIDTH:tl.constexpr, DYN:tl.constexpr):
    pid=tl.program_id(0)
    row=pid//(2048//WIDTH)
    col=pid%(2048//WIDTH)*WIDTH+tl.arange(0,WIDTH)
    acc=tl.full((WIDTH,),0.,dtype=tl.float32)
    for k in tl.static_range(8):
        i=tl.load(Id+row*8+k)
        take=(i>=0)&(i<128)
        addr=X+row*16384+k*2048+col
        if DYN:
            if take:
                acc+=tl.load(addr).to(tl.float32)
        else:
            acc+=tl.load(addr,mask=take,other=0.).to(tl.float32)
    tl.store(Out+row*2048+col,acc.to(tl.bfloat16))
