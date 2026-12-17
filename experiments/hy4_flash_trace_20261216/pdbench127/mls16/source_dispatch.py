"""Correlate saved queue dimensions with the ef0832f launcher. No addresses are emitted."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from zipfile import ZipFile
from audit import PARAMS
from flash_ref import require

SHA='ef0832f19b731030c87225d81495bb982e383c03'
ROOT='csrc/megamoe/'
PIN={'mega_moe_w4a8_mls.cu':'7268b416892f01de88d99faa17fd86ef4d75507983baad5dc6842bba30043d60',
     'kernels/w4a8_mls/mega_moe_kernel_w4a8_mls.cuh':'a43b6c9dd1f060dd99ee609d84e64d427c44dde39f08f3077f9a7cb4d1c9d2d6',
     'kernels/w4a8_mls/buffer_layout_w4a8_mls.cuh':'0203e4eacd603c388f6e137c153fddfddb9fc4bbd5d9b223a67a7657a5cb5491'}


def automatic(rows,cap):
    require(0<=rows<=cap,'invalid shape')
    bf=cap<=256
    if bf or (rows<=128 and rows*16<16*32):
        if bf and rows<=128 and rows*16<=2*32:
            return '1w-BF16'
        return '4w-BF16' if bf else '4w-INT8'
    return 'generic-prefill'


def decode(record):
    # MlsFusedParams has six pointers, UncachedIpcOffsets (10 uint64),
    # comb_sc_off, six packed divisors, nine int32 fields and a clamp.
    require(len(record)==480,'not a complete packet')
    off=struct.unpack_from('<10Q',record,6*8)
    rank,ep,epr,t,h,ih,k,p,hot,clamp=struct.unpack_from('<9if',record,(6+10+1+6)*8)
    require((ep,epr,h,ih,k,clamp)==(16,32,1536,1536,16,10.) and 0<=rank<16,'wrong model')
    cap,rem=divmod(struct.unpack_from('<Q',record,(6+10)*8)[0],k*h)
    expected=[0]
    for size in (1024,ep*epr*4,ep*epr*4,cap*k*4,cap*8,cap*4,cap*h,cap*k*8,cap*k*4):
        expected.append((expected[-1]+size+255)//256*256)
    require(rem==0 and cap%64==0 and t<=cap and tuple(expected)==off,'IPC offsets inconsistent')
    return rank,(t,cap,h,ih,k,ep,epr,p,hot)


def analyze(repo,wheel,archive):
    def git_data(path):
        return subprocess.check_output(['git','-C',str(repo),'show',SHA+':'+path])
    for name,digest in PIN.items():
        require(hashlib.sha256(git_data(ROOT+name)).hexdigest()==digest,'source mismatch')
    modules=['__init__.py','mega_moe.py','_w4a8_mls.py']
    with ZipFile(wheel) as z:
        for name in modules:
            path='deepgemm/mega/'+name
            require(git_data(path)==z.read(path),'wheel source mismatch')
    ranks=set()
    packets=Counter()
    blank=0
    for f in sorted((archive/'dumps').glob('*.txt')):
        if not f.stat().st_size:
            blank+=1
            continue
        text=f.read_text(errors='replace')
        records=PARAMS.findall(text)
        require(records and len(records)==text.count('w4a8_mls_fused_kernelILi0ELi0ELi0ELi1ELb0ELb1EEE'),
                'wrong specialization or incomplete evidence')
        for size,raw in records:
            require(int(size)==480,'unexpected packet size')
            rank,dims=decode(bytes.fromhex(raw))
            ranks.add(rank)
            packets[dims]+=1
    require(len(ranks)==11 and sum(packets.values())==22 and blank==4,'archive mismatch')
    return dict(source=SHA,matched_python=modules,distinct_ranks=len(ranks),empty_dumps=blank,
        queued_records=[dict(count=v,rows=d[0],capacity=d[1],h=d[2],ih=d[3],topk=d[4],ep=d[5],epr=d[6],
                            pull=d[7],hot=d[8]) for d,v in packets.items()],
        default_dispatch={str(cap):{str(t):automatic(t,cap) for t in (3,17,31,32,63,64)}
                          for cap in (64,256,1280,3072,4608)},
        faulting_instruction='unknown',classification='queue observations and source-based inference')


if __name__=='__main__':
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2))
