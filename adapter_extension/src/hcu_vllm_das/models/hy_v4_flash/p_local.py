"""Isolated N1 experiment. Pin only the calling worker thread to its device's local node."""
import ctypes
import os
from pathlib import Path
import re
import threading


def cpus(text):
    result=set()
    for piece in text.strip().split(','):
        match=re.fullmatch(r'(\d+)(?:-(\d+))?',piece)
        if not match:
            raise ValueError('bad CPU list')
        a,b=int(match[1]),int(match[2] or match[1])
        if a>b or b>65535 or not result.isdisjoint(range(a,b+1)):
            raise ValueError('invalid CPU range')
        result.update(range(a,b+1))
    return result


def select(bdf,allowed,root=Path('/sys')):
    bdf=bdf.lower()
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]',bdf):
        raise ValueError('expected a complete PCI address')
    pci=root/'bus/pci/devices'/bdf
    if (pci/'vendor').read_text().strip()!='0x1d94' or (pci/'device').read_text().strip()!='0x6430':
        raise ValueError('unexpected HCU')
    node=int((pci/'numa_node').read_text())
    if node not in (0,1):
        raise ValueError('unknown locality')
    pool=cpus((root/f'devices/system/node/node{node}/cpulist').read_text())
    if cpus((pci/'local_cpulist').read_text())!=pool:
        raise ValueError('local and node lists differ')
    target=pool & set(allowed)
    if len(target)<8 or target==set(allowed):
        raise ValueError('not enough CPUs or N1 changes nothing')
    return node,target


def device_bdf(index):
    api=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so').hipDeviceGetPCIBusId
    api.argtypes=[ctypes.POINTER(ctypes.c_char),ctypes.c_int,ctypes.c_int]
    api.restype=ctypes.c_int
    buf=ctypes.create_string_buffer(64)
    if api(buf,len(buf),index)!=0:
        raise RuntimeError('cannot query this worker device')
    return buf.value.decode('ascii').lower()


def bind(config):
    import torch
    from .indexpool_dynamic_gate import small_producer

    p=config.parallel_config
    # The two opt-in P8 services have independent eight-rank worlds. Keep the
    # existing per-device NUMA policy for each service without admitting any
    # other smaller topology to the P16 experiment.
    pcp_size = p.prefill_context_parallel_size if small_producer(config) else 16
    if not (os.environ.get('HY4_P_N1')=='1' and p.enable_expert_parallel
            and (p.prefill_context_parallel_size,p.data_parallel_size,p.tensor_parallel_size,
                 p.pipeline_parallel_size,p.decode_context_parallel_size)==(pcp_size,1,1,1,1)
            and getattr(config.kv_transfer_config,'kv_role',None)=='kv_producer'
            and config.speculative_config is None and not p.numa_bind
            and torch.version.hip and torch.cuda.is_initialized()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size()==pcp_size
            and threading.get_native_id()==os.getpid()):
        raise RuntimeError('N1 requires an initialized admitted PCP worker main thread')
    index=torch.cuda.current_device()
    rank=torch.distributed.get_rank()
    bdf=device_bdf(index)
    original=os.sched_getaffinity(0)
    node,target=select(bdf,original)
    os.sched_setaffinity(0,target)
    if os.sched_getaffinity(0)!=target:
        os.sched_setaffinity(0,original)
        raise RuntimeError('worker cpuset changed')
    print(f'HY4_N1 rank={rank} device={index} pci={bdf} node={node} cpus={len(target)}',flush=True)
