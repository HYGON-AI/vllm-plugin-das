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
    library_path = '/opt/dtk/lib/libamdhip64.so'
    try:
        library = ctypes.CDLL(library_path)
    except OSError as exc:
        detail = str(exc).lower()
        if exc.errno in (1, 13) or "permission denied" in detail:
            reason = "permission denied"
        elif "not found" in detail and (
            "version " in detail or "glibcxx_" in detail or "glibc_" in detail
        ):
            reason = "incompatible runtime version"
        elif "undefined symbol" in detail or "symbol not found" in detail:
            reason = "missing symbol or incompatible runtime version"
        elif exc.errno == 2 or "no such file" in detail or "not found" in detail:
            reason = "runtime or dependency missing from the library path"
        elif "file too short" in detail:
            reason = "truncated binary"
        elif any(
            marker in detail
            for marker in ("wrong elf", "invalid elf", "elf class", "invalid image", "exec format")
        ):
            reason = "incompatible or corrupt binary"
        else:
            reason = "dynamic loader failure"
        message = f"Cannot load the HIP runtime: {reason}"
        # Keep actionable system ABI details without echoing private paths.
        import re

        tokens = re.findall(
            r"\b(?:lib(?:numa|elf|stdc\+\+|gcc_s|c|m|drm|hsa-runtime64|z|tinfo|ffi|"
            r"pthread|dl|gomp|atomic|unwind|pciaccess)\.so(?:\.\d+)*"
            r"|(?:GLIBCXX|GLIBC|CXXABI|GCC)_[0-9]+(?:\.[0-9]+)+"
            r"|hip(?:MemAddressReserve|MemAddressFree|MemCreate|MemRelease|MemMap|"
            r"MemUnmap|MemSetAccess|HostMalloc|HostFree|HostRegister|HostUnregister|"
            r"HostGetDevicePointer|DeviceGetPCIBusId|DevicePrimaryCtxRetain|"
            r"CtxSetCurrent|GetDevice|SetDevice|Malloc|Free|Memcpy|Init))\b",
            str(exc),
        )
        if tokens:
            message += " (" + ", ".join(dict.fromkeys(tokens)) + ")"
        if exc.errno is not None:
            raise OSError(exc.errno, message) from None
        raise OSError(message) from None
    try:
        api = library.hipDeviceGetPCIBusId
    except AttributeError:
        raise RuntimeError("Missing HIP runtime symbol: hipDeviceGetPCIBusId") from None
    api.argtypes=[ctypes.POINTER(ctypes.c_char),ctypes.c_int,ctypes.c_int]
    api.restype=ctypes.c_int
    buf=ctypes.create_string_buffer(64)
    if api(buf,len(buf),index)!=0:
        raise RuntimeError('cannot query this worker device')
    return buf.value.decode('ascii').lower()


def bind(config):
    import torch
    p=config.parallel_config
    if not (os.environ.get('HY4_P_N1')=='1' and p.enable_expert_parallel
            and (p.prefill_context_parallel_size,p.data_parallel_size,p.tensor_parallel_size,
                 p.pipeline_parallel_size,p.decode_context_parallel_size)==(16,1,1,1,1)
            and getattr(config.kv_transfer_config,'kv_role',None)=='kv_producer'
            and config.speculative_config is None and not p.numa_bind
            and torch.version.hip and torch.cuda.is_initialized()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size()==16
            and threading.get_native_id()==os.getpid()):
        raise RuntimeError('N1 requires an initialized PCP16 worker main thread')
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
