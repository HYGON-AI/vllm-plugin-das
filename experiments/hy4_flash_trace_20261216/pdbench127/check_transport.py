"""No GPU or weights. Run native CPU metadata SUM on isolated anonymous memory."""
import ctypes as C
import mmap
import runpy
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def check(module):
    backend = runpy.run_path(module)
    lib = backend['_load_library']()
    assert lib is not None
    n = lib.hcu_meta_size_v1()
    world, size = 16, 112
    buf = mmap.mmap(-1, n)
    p = C.addressof(C.c_char.from_buffer(buf))
    assert lib.hcu_meta_init_v1(p,n,world,size) == 0
    def step(rank):
        row = (C.c_int32*size)()
        for epoch in range(1,65):
            for j in range(size):
                row[j]=0
            for field in range(7):
                row[16*field+rank]=((epoch+field+rank)%17)-1 if field!=4 else 0
            rc=lib.hcu_meta_sum_v1(p,n,rank,epoch,C.addressof(row),size,5_000_000_000)
            if rc: raise RuntimeError((rank,epoch,rc))
            assert all(row[j]==(((epoch+j//16+j%16)%17)-1 if j//16!=4 else 0)
                       for j in range(size))
        return rank
    try:
        with ThreadPoolExecutor(max_workers=world) as pool:
            assert list(pool.map(step,range(world)))==list(range(world))
    finally:
        buf.close()
    print('OK native CPU metadata, 16 threads, 64 epochs, 112 int32 each, no accelerator')

if __name__=='__main__':
    check(sys.argv[1])
