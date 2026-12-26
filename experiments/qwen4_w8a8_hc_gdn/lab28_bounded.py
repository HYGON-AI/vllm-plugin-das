import torch
import triton
import triton.language as tl


@triton.jit
def _combo(X, Map, W, States, Index, Init, Q, K, V, N, S0, S1, S2,
               NULL: tl.constexpr, M: tl.constexpr, C: tl.constexpr,
               D: tl.constexpr):
    row = tl.program_id(0) * M
    col = tl.program_id(1) * C + tl.arange(0, C)
    slot = tl.load(Index).to(tl.int64)
    if slot == NULL:
        return
    w0 = tl.load(W + col * 4)
    w1 = tl.load(W + col * 4 + 1)
    w2 = tl.load(W + col * 4 + 2)
    w3 = tl.load(W + col * 4 + 3)
    if row == 0:
        s = States + slot * S0 + col * S1
        init = tl.load(Init).to(tl.int1)
        a = tl.load(s, init, 0.)
        b = tl.load(s + S2, init, 0.)
        c = tl.load(s + 2 * S2, init, 0.)
        tl.debug_barrier()
        tl.store(s, tl.load(X + tl.load(Map + (N - 3)) * D + col))
        tl.store(s + S2, tl.load(X + tl.load(Map + (N - 2)) * D + col))
        tl.store(s + 2 * S2, tl.load(X + tl.load(Map + (N - 1)) * D + col))
    else:
        a = tl.load(X + tl.load(Map + (row - 3)) * D + col)
        b = tl.load(X + tl.load(Map + (row - 2)) * D + col)
        c = tl.load(X + tl.load(Map + (row - 1)) * D + col)
    group = tl.program_id(1)
    for i in tl.static_range(M):
        d = tl.load(X + tl.load(Map + (row + i)) * D + col)
        acc = tl.full((C,), 0., dtype=tl.float32)
        acc += a * w0
        acc += b * w1
        acc += c * w2
        acc += d * w3
        activated = (acc / (1 + tl.exp(-acc))).to(tl.bfloat16)
        if group < 4096 // C:
            val = tl.reshape(activated, (C // 128, 128)).to(tl.float32)
            sq = tl.sum(val * val, axis=1)
            inv = 1.0 / tl.sqrt(sq + 1e-6)
            norm = tl.reshape(val * inv[:, None], (C,))
            if group < 2048 // C:
                tl.store(Q + (row+i) * 2048 + col, norm)
            else:
                tl.store(K + (row+i) * 2048 + (col - 2048), norm)
        else:
            tl.store(V + (row+i) * 4096 + (col - 4096), activated)
        a, b, c = b, c, d


@triton.jit
def _gates(A, B, AL, DB, G, Beta, C: tl.constexpr):
    ix = tl.program_id(0) * C + tl.arange(0,C)
    a = tl.load(A+ix).to(tl.float32)
    b = tl.load(B+ix).to(tl.float32)
    al = tl.load(AL+ix%32).to(tl.float32)
    db = tl.load(DB+ix%32).to(tl.float32)
    x = a+db
    sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
    sp = tl.where(x <= 20., sp, x)
    tl.store(G+ix,-tl.exp(al)*sp)
    tl.store(Beta+ix,tl.sigmoid(b))


def run(x, indices, w, state, idx, init, null, a, b, al, db, m,c,nw):
    pitch,n=x.stride(0),indices.numel()
    assert x.shape[1]==8192 and x.stride(1)==1 and n%32==0 and indices.is_contiguous() and w.is_contiguous()
    assert m in (8,16) and c in (512,1024,2048) and 8192%c==0 and n>0
    assert a.shape==b.shape==(n,32) and a.is_contiguous() and b.is_contiguous()
    assert w.shape==(8192,4) and state.size(1)==8192 and state.size(2)>=3
    q=x.new_empty((n,16,128))
    k=torch.empty_like(q)
    v=x.new_empty((n,32,128))
    g=x.new_empty((n,32),dtype=torch.float32)
    beta=torch.empty_like(g)
    _combo[(n//m,x.shape[1]//c)](x,indices,w,state,idx,init,q,k,v,n,*state.stride(),null,m,c,pitch,num_warps=nw,num_stages=1)
    _gates[(n//32,)](a,b,al,db,g,beta,1024,num_warps=4)
    return q,k,v,g,beta
