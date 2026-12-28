#!/usr/bin/env python3
"""Compare immutable H32 and H64 baselines with generated HIP candidates.

Inputs are synthetic. Logs contain no prompts. This program has no service
endpoint and does not install kernels or alter model settings.
"""
import argparse
import ctypes
import json
from pathlib import Path
import statistics

from build import CUID, FLAGS, HEADERS, PINS, SYMBOL, digest


def load_family(root, heads):
    names = ("dsa_base", "dsa_wait4", "dsa_hot") if heads == 32 else ("swa_base", "swa_hot")
    symbol = SYMBOL[heads]
    handles, functions, hashes = [], {}, {}
    for i, name in enumerate(names):
        d = root / name
        meta = json.loads((d / "build.json").read_text())
        library = d / ("lib" + symbol + ".so")
        expected = PINS[name]
        if (not meta["compiled"] or meta["heads"] != heads or meta["variant"] != name
                or tuple(meta["source_sha256"]) != expected
                or (digest(d / "candidate.h"), digest(d / "native.hip")) != expected
                or digest(library) != meta["library_sha256"]
                or meta["headers"] != HEADERS or meta["flags"] != [f"-cuid={CUID[name]}", *FLAGS]):
            raise ValueError(f"Build manifest mismatch for {name}")
        handles.append(ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_LOCAL))
        entry = getattr(handles[-1], symbol)
        entry.restype = ctypes.c_int
        entry.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * (8 if heads == 32 else 7)
                          + [ctypes.c_float, ctypes.c_void_p])
        functions["live" if i == 0 else name] = entry
        hashes[name] = meta["library_sha256"]
    return handles, functions, hashes


def make_inputs(torch, h, rows, locality, padded):
    kw = dict(device='cuda',dtype=torch.int32)
    fkw = dict(device='cuda',dtype=torch.bfloat16)
    q = torch.randn(rows, 64 if padded else h, 576, **fkw)[:, :h].mul_(.125)
    context = 311296
    kv = torch.randn(context, 1, 576, **fkw).mul_(.25)
    sink = torch.linspace(-1,1,h,device='cuda',dtype=torch.float32)
    n = 512 if h==64 else 2048
    lanes = torch.arange(n, **kw).reshape(1,n)
    r = torch.arange(rows, **kw).reshape(rows,1)
    if locality == 'window':
        # Contiguous, sliding windows with many keys shared by adjacent rows.
        idx = (r + 16384 + lanes).contiguous()
    elif locality == 'grouped':
        # 511 complete groups of four plus one causal tail. Sorted, many
        # neighboring queries share most prefixes. Synthetic, not a dump.
        shared = torch.randint((context-4096)//4, ((rows+31)//32,511), **kw)
        shared = shared.repeat_interleave(32, dim=0)[:rows]
        shared[:, :48] = torch.randint((context-4096)//4, (rows,48), **kw)
        prefix = shared.sort(dim=1).values * 4
        tail = (context-4096) + (r%1024)*4
        idx = (torch.cat([prefix,tail],dim=1)[:,:,None]+torch.arange(4,**kw)).reshape(rows,n)
        idx.masked_fill_(lanes >= n - (r%4), -1)
    elif locality == 'random':
        idx = torch.randint(context,(rows,n),**kw)
        idx.masked_fill_(lanes >= n - (r%4), -1)
    elif locality == 'guard':
        idx = torch.randint(context,(rows,n),**kw)
        idx.masked_fill_(lanes >= (r*73)%(n+1), -1)
        idx[1,:] = 0
        idx[2,::2] = -1
        idx[3,:] = context - 1
    else:
        raise ValueError(locality)
    return q,kv,idx.contiguous(),sink


def outputs(torch, h, rows, padded):
    owner = torch.full((rows+2, 64 if padded else h,512),-123,
                       dtype=torch.bfloat16,device='cuda')
    lse = torch.full((rows+2,h),-123,dtype=torch.float32,device='cuda')
    maximum = torch.full_like(lse,-123)
    def check():
        for b in (owner,lse,maximum):
            assert (b[0]==-123).all().item() and (b[-1]==-123).all().item(), 'row guard'
        if h==32 and padded:
            assert (owner[1:-1,h:]==-123).all().item(), 'head guard'
    return (owner[1:-1,:h],lse[1:-1],maximum[1:-1]),check


def trial(torch, h, fn, rows, locality, repeat, loops):
    padded = h==32 and locality=='guard'
    q,kv,idx,sink = make_inputs(torch,h,rows,locality,padded)
    initial = tuple(t.clone() for t in (idx,sink))
    control, ref_check = outputs(torch,h,rows,padded)
    actual, test_check = outputs(torch,h,rows,padded)
    callargs = {}
    for name in fn:
        out,lse,mx = control if name=='live' else actual
        args = [x.data_ptr() for x in (q,kv,idx,sink,out,lse,mx)] + [
            rows, h, kv.shape[0], q.stride(0), q.stride(1), kv.stride(0), idx.stride(0)]
        if h == 32:
            args.append(out.stride(0))
        callargs[name] = args + [576**(-.5), torch.cuda.current_stream().cuda_stream]
    def launch(name):
        result = fn[name](*callargs[name])
        if result != 0:
            raise RuntimeError('HIP error: %s %d' % (name,result))
    # Two distinct input revisions plus deterministic repeated launches.
    for rev in range(2):
        if rev:
            q.add_(.01953125)
            kv.mul_(.875)
            if locality=='guard':
                idx[0,0] = 7
                idx[-1,0] = -1
        for t in control:
            t.fill_(-255)
        launch('live')
        torch.cuda.synchronize()
        for name in fn:
            if name == 'live':
                continue
            for it in range(3 if locality=='guard' else 2):
                for test in actual:
                    test.fill_(-127)
                launch(name)
                torch.cuda.synchronize()
                for tag, wanted, observed in zip(('out','lse','max'),control,actual):
                    dtype = torch.int32 if wanted.dtype==torch.float32 else torch.int16
                    if not torch.equal(wanted.view(dtype),observed.view(dtype)):
                        raise ArithmeticError(f'bit mismatch {h=} {name=} {tag=} {rev=} {it=} {rows=} {locality=}')
                ref_check()
                test_check()
    if locality == 'guard':
        initial[0][0,0] = 7
        initial[0][-1,0] = -1
    assert torch.equal(idx,initial[0])
    assert torch.equal(sink,initial[1])
    timings = {name:[] for name in fn}
    if locality != 'guard':
        for _ in range(3):
            for name in fn:
                launch(name)
        torch.cuda.synchronize()
        events = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                  for _ in fn]
        names = list(fn)
        for i in range(repeat):
            order = names if i%2==0 else list(reversed(names))
            for (a,b),name in zip(events,order):
                a.record()
                for _ in range(loops):
                    launch(name)
                b.record()
            torch.cuda.synchronize()
            for (a,b),name in zip(events,order):
                timings[name].append(a.elapsed_time(b)/loops)
    medians = {k:statistics.median(v) for k,v in timings.items() if v}
    return dict(heads=h, keys=512 if h==64 else 2048,rows=rows,locality=locality,
                padded_h64=padded, output_lse_max_bit_exact=True,guard_pass=True,
                median_ms=medians, raw_ms=timings)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to check device and output buffers")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("builds", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--heads", type=int, nargs="+", choices=[32, 64], default=[32, 64])
    p.add_argument("--rows", type=int, nargs="+", default=[5455, 10208])
    p.add_argument("--repeat", type=int, default=12)
    p.add_argument("--loops", type=int, default=2)
    a = p.parse_args()
    if a.repeat < 4 or a.repeat % 2 or a.loops < 1 or any(n < 1 or n > 10240 for n in a.rows):
        p.error("Choose even repeats >=4, loops >=1 and 1..10240 rows")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one isolated GPU")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        raise RuntimeError("These kernels target gfx938 with 64 CUs")
    torch.manual_seed(20261228)
    torch.set_num_threads(1)
    record = dict(scope="synthetic operator only", torch=torch.__version__,
                  hardware=props.gcnArchName, libraries={}, cases=[], complete=False)
    with a.result.open("x") as out:
        json.dump(record, out)
    with torch.inference_mode():
        for h in a.heads:
            handles, fn, hashes = load_family(a.builds, h)
            record["libraries"][str(h)] = hashes
            layouts = ("grouped", "random") if h == 32 else ("window", "random")
            jobs = [(67, "guard")] + [(n, layout) for n in a.rows for layout in layouts]
            for n, mode in jobs:
                case = trial(torch, h, fn, n, mode, a.repeat, a.loops)
                record["cases"].append(case)
                print(h, n, mode, "bit-exact", case["median_ms"], flush=True)
                a.result.write_text(json.dumps(record, indent=2) + "\n")
    record["complete"] = True
    a.result.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
