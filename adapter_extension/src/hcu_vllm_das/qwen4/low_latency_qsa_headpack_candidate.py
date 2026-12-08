# SPDX-License-Identifier: Apache-2.0
"""QSA index scoring: share key tiles across four packed heads.

Large context capacities use a bounded grid that visits only visible tiles.
The output retains full context capacity for the installed exact top-k.
"""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def score_headpack(Q,K,TABLE,REQ,POS,LEN,VISIBLE,OUT,
                  SQ0:tl.constexpr,SQ1:tl.constexpr,SQ2:tl.constexpr,
                  SK0:tl.constexpr,SK1:tl.constexpr,SK3:tl.constexpr,
                  ST0:tl.constexpr,ST1:tl.constexpr,SO:tl.constexpr,
                  M:tl.constexpr,COLS:tl.constexpr,PAGES:tl.constexpr,REQUESTS:tl.constexpr,
                  DIV:tl.constexpr,PAGE:tl.constexpr,TABLE_WIDTH:tl.constexpr,
                  RATIO:tl.constexpr,BN:tl.constexpr,UPCAST:tl.constexpr):
    row=tl.arange(0,4)
    req=tl.load(REQ+row,row<M,-1)
    safe_req=tl.minimum(tl.maximum(req,0),REQUESTS-1)
    valid_row=(row<M)&(req>=0)&(req<REQUESTS)
    pos=tl.load(POS+row,row<M,0)
    seq=tl.load(LEN+safe_req,valid_row,0)
    visible=tl.minimum((pos+1)//RATIO,seq//RATIO)
    if tl.program_id(0)==0:tl.store(VISIBLE+row,visible,row<M)
    if tl.program_id(0)*BN>=tl.max(tl.where(row<M,visible,0),0):return
    col=tl.program_id(0)*BN+tl.arange(0,BN)
    logical_page=col//PAGE;offset=col%PAGE
    valid_col=(col<COLS)&(logical_page<TABLE_WIDTH)
    safe_logical=tl.minimum(logical_page,TABLE_WIDTH-1)
    score=tl.zeros((4,BN),tl.float32);valid=tl.full((4,BN),False,tl.int1)
    request=tl.min(tl.where(valid_row,safe_req,REQUESTS),0)
    packed=tl.arange(0,16);packed_row=packed//4;packed_head=packed%4
    d=tl.arange(0,128);head=tl.arange(0,4)
    while request<REQUESTS:
        in_request=valid_row&(safe_req==request)
        request_visible=tl.max(tl.where(in_request,visible,0),0)
        if tl.program_id(0)*BN<request_visible:
            page=tl.load(TABLE+request*ST0+safe_logical*ST1,valid_col,-1)
            key_valid=valid_col&(page>=0)&(page<PAGES)
            safe_page=tl.maximum(page,0).to(tl.int64)
            keys=tl.load(K+safe_page[None,:]*SK0+offset[None,:]*SK1+d[:,None]*SK3,key_valid[None,:],0.0)
            row_req=tl.load(REQ+packed_row,packed_row<M,-1)
            query=tl.load(Q+packed_row[:,None]*SQ0+packed_head[:,None]*SQ1+d[None,:]*SQ2,
                          (packed_row[:,None]<M)&(row_req[:,None]==request),0.0)
            if UPCAST:
                keys=keys.to(tl.bfloat16);query=query.to(tl.bfloat16)
            else:keys=keys.to(query.dtype)
            dots=tl.maximum(tl.dot(query,keys,out_dtype=tl.float32),0.)
            terms=tl.reshape(dots,(4,4,BN))
            request_score=tl.zeros((4,BN),tl.float32)
            for h in tl.static_range(4):
                request_score+=tl.sum(tl.where(head[None,:,None]==h,terms,0.),1)
            keep=in_request[:,None]&key_valid[None,:]&(col[None,:]<visible[:,None])
            score=tl.where(keep,request_score,score);valid|=keep
        request=tl.min(tl.where(valid_row&(safe_req>request),safe_req,REQUESTS),0)
    tl.store(OUT+row[:,None]*SO+col[None,:],tl.where(valid,score/DIV,-float('inf')),
             (row[:,None]<M)&(col[None,:]<COLS))


@triton.jit
def score_headpack_persistent(Q,K,TABLE,REQ,POS,LEN,VISIBLE,OUT,
                  SQ0:tl.constexpr,SQ1:tl.constexpr,SQ2:tl.constexpr,
                  SK0:tl.constexpr,SK1:tl.constexpr,SK3:tl.constexpr,
                  ST0:tl.constexpr,ST1:tl.constexpr,SO:tl.constexpr,
                  M:tl.constexpr,COLS:tl.constexpr,PAGES:tl.constexpr,REQUESTS:tl.constexpr,
                  DIV:tl.constexpr,PAGE:tl.constexpr,TABLE_WIDTH:tl.constexpr,
                  RATIO:tl.constexpr,BN:tl.constexpr,UPCAST:tl.constexpr):
    row=tl.arange(0,4)
    req=tl.load(REQ+row,row<M,-1)
    safe_req=tl.minimum(tl.maximum(req,0),REQUESTS-1)
    valid_row=(row<M)&(req>=0)&(req<REQUESTS)
    pos=tl.load(POS+row,row<M,0)
    seq=tl.load(LEN+safe_req,valid_row,0)
    visible=tl.minimum((pos+1)//RATIO,seq//RATIO)
    if tl.program_id(0)==0:tl.store(VISIBLE+row,visible,row<M)
    end=tl.cdiv(tl.minimum(COLS,tl.max(tl.where(row<M,visible,0),0)),BN)
    for tile in range(tl.program_id(0),end,tl.num_programs(0)):
        col=tile*BN+tl.arange(0,BN)
        logical_page=col//PAGE;offset=col%PAGE
        valid_col=(col<COLS)&(logical_page<TABLE_WIDTH)
        safe_logical=tl.minimum(logical_page,TABLE_WIDTH-1)
        score=tl.zeros((4,BN),tl.float32);valid=tl.full((4,BN),False,tl.int1)
        request=tl.min(tl.where(valid_row,safe_req,REQUESTS),0)
        packed=tl.arange(0,16);packed_row=packed//4;packed_head=packed%4
        d=tl.arange(0,128);head=tl.arange(0,4)
        while request<REQUESTS:
            in_request=valid_row&(safe_req==request)
            request_visible=tl.max(tl.where(in_request,visible,0),0)
            if tile*BN<request_visible:
                page=tl.load(TABLE+request*ST0+safe_logical*ST1,valid_col,-1)
                key_valid=valid_col&(page>=0)&(page<PAGES)
                safe_page=tl.maximum(page,0).to(tl.int64)
                keys=tl.load(K+safe_page[None,:]*SK0+offset[None,:]*SK1+d[:,None]*SK3,key_valid[None,:],0.0)
                row_req=tl.load(REQ+packed_row,packed_row<M,-1)
                query=tl.load(Q+packed_row[:,None]*SQ0+packed_head[:,None]*SQ1+d[None,:]*SQ2,
                              (packed_row[:,None]<M)&(row_req[:,None]==request),0.0)
                if UPCAST:
                    keys=keys.to(tl.bfloat16);query=query.to(tl.bfloat16)
                else:keys=keys.to(query.dtype)
                dots=tl.maximum(tl.dot(query,keys,out_dtype=tl.float32),0.)
                terms=tl.reshape(dots,(4,4,BN))
                request_score=tl.zeros((4,BN),tl.float32)
                for h in tl.static_range(4):
                    request_score+=tl.sum(tl.where(head[None,:,None]==h,terms,0.),1)
                keep=in_request[:,None]&key_valid[None,:]&(col[None,:]<visible[:,None])
                score=tl.where(keep,request_score,score);valid|=keep
            request=tl.min(tl.where(valid_row&(safe_req>request),safe_req,REQUESTS),0)
        tl.store(OUT+row[:,None]*SO+col[None,:],tl.where(valid,score/DIV,-float('inf')),
                 (row[:,None]<M)&(col[None,:]<COLS))


def score(q,k,table,req,pos,lens,compress_ratio,*,num_columns=None,score_scale=None,bn=64,warps=4,stages=2,resources=None):
    assert q.ndim==3 and 1<=q.shape[0]<=4 and q.shape[1:]==(4,128)
    assert k.ndim==4 and k.shape[2:]==(1,128)
    columns=table.shape[1]*k.shape[1] if num_columns is None else num_columns
    out=torch.empty((q.shape[0],columns),device=q.device,dtype=torch.float32)
    visible=torch.empty((q.shape[0],),device=q.device,dtype=torch.int32)
    if columns==0:return out,visible
    # Short-context graphs keep the existing one-tile launch unchanged.
    # Wide graphs must not launch work proportional to the configured 1M cap.
    persistent = columns > 4096
    kernel = score_headpack_persistent if persistent else score_headpack
    grid = min(triton.cdiv(columns, bn), 512) if persistent else triton.cdiv(columns, bn)
    kk=kernel[(grid,)](q,k,table,req,pos,lens,visible,out,
        *q.stride(),k.stride(0),k.stride(1),k.stride(3),*table.stride(),out.stride(0),
        q.shape[0],columns,k.shape[0],table.shape[0],math.sqrt(128) if score_scale is None else score_scale,
        k.shape[1],table.shape[1],compress_ratio,bn,q.dtype in (torch.float8_e4m3fn,torch.float8_e4m3fnuz),
        num_warps=warps,num_stages=stages)
    if resources is not None:resources.update(regs=kk.n_regs,spills=kk.n_spills,shared=kk.metadata.shared)
    return out,visible
