# SPDX-License-Identifier: Apache-2.0
"""GLM54 E4M3FN pages. Only the DSA index and compute operands are BF16."""
import torch
from .. import glm54_wire as wire
from ..glm54_parallel import attend
from . import direct

ROW = 32768 + 512 * 4
lib = direct.lib
lib.first8.argtypes = lib.first.argtypes
lib.second8.argtypes = lib.second.argtypes
lib.convert8.argtypes = [direct.P, direct.P, direct.I, direct.I, direct.P]


class Page:
    def __init__(self, raw):
        self.data = raw

    def __len__(self):
        return len(self.data)

    def index_copy_(self, dim, idx, x):
        self.data.index_copy_(dim, idx, wire.encode(x))

    def index_select(self, dim, idx):
        return wire.decode(self.data.index_select(dim, idx))


def split(p):
    # uint8 views preserve bytes even when the backend uses an FP8 dtype.
    if p.element_size() != 1 or not p.is_contiguous():
        raise ValueError("expected contiguous one-byte storage")
    raw = p.view(torch.uint8).flatten()
    n = len(p)
    page = Page(raw[:n*612].view(n, 612))
    index = raw[n*612:n*868].view(torch.bfloat16).view(n,128)
    capacity = (len(raw)-n*868)//ROW
    hot = raw[n*868:n*868+capacity*ROW].view(capacity,ROW)
    return page,index,hot


def convert(x, data, pack):
    if (data.dtype != torch.uint8 or data.shape != (len(x),ROW)
            or x.dtype != torch.bfloat16 or x.shape != (len(x),2,64,256)
            or not x.is_contiguous() or not data.is_contiguous()
            or not x.is_cuda or x.device != data.device or data.data_ptr()%8):
        raise ValueError("invalid expanded FP8 buffers")
    if lib.convert8(x.data_ptr(),data.data_ptr(),len(x),pack,torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("FP8 conversion failed")


def pack(x, data):
    convert(x,data,1)


def unpack(data):
    x = data.new_empty((len(data),2,64,256),dtype=torch.bfloat16)
    convert(x,data,0)
    return x


class Work(direct.Work):
    def qk(self, pg, q):
        if lib.first8(pg,q.data_ptr(),self.a,self.st,self.addr):
            raise RuntimeError("FP8 paged QK failed")

    def pv(self, pg):
        if lib.second8(pg,self.b,self.c,self.d,self.st,self.addr):
            raise RuntimeError("FP8 paged PV failed")


def attention(works,q,main,tail,n,win):
    for bank in (main,tail,win):
        if bank is not None and (bank.dtype != torch.uint8 or bank.shape != (len(bank),ROW)
                or not bank.is_contiguous() or bank.data_ptr()%8 or bank.device != q.device):
            raise ValueError("invalid FP8 attention bank")
    pg = direct.descriptor(main,tail,n,win)
    if 1223 <= pg.n <= 1243:
        history = unpack(torch.cat((main[:896],tail[:n-896])))
        return attend(q,history,q.new_tensor([n-1],dtype=torch.long),None,unpack(win))
    key = (pg.n,torch.cuda.current_stream().cuda_stream)
    if key not in works:
        works[key] = Work(pg.n)
    return works[key].run(pg,q)
