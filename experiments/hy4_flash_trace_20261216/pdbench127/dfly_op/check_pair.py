"""Isolated CPU interpreter or single-card test, outside pdbench."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", action="store_true", help="Only when no service owns the test card")
parser.add_argument("--cpu-rne", action="store_true",
                    help="Simulate BF16 nearest-even casts instead of the CPU interpreter truncation")
args = parser.parse_args()
if args.cpu_rne and args.gpu:
    parser.error("CPU interpreter option only")
if not args.gpu:
    os.environ.update(TRITON_INTERPRET="1", OMP_NUM_THREADS="1", ROCR_VISIBLE_DEVICES="")
import torch
src = Path(__file__).with_name('dfly_rms_pair.py')
if not src.exists():
    src = Path(__file__).resolve().parents[4]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/dfly_rms_pair.py'
spec = importlib.util.spec_from_file_location('dfly_rms_pair', src)
fused = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fused)
if args.cpu_rne:
    from triton.runtime import interpreter
    import triton.language as tl
    original = interpreter._convert_float

    def float_cast(data, old, new, rounding):
        if old == tl.float32 and new == tl.bfloat16 and rounding is None:
            return torch.from_numpy(data.copy()).bfloat16().view(torch.uint16).numpy()
        return original(data, old, new, rounding)

    interpreter._convert_float = float_cast
dev = 'cuda' if args.gpu else 'cpu'
torch.manual_seed(5732)


def rms(x, w):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.e-5)).to(w.dtype) * w


def tensor(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device=dev)


def bench(fn):
    import statistics
    for _ in range(12):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(7):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(100):
            fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 10)
    return round(statistics.median(times), 3)


@torch.inference_mode()
def run(rows):
    h = tensor(rows, 6, 3072)[:, 1]
    e = tensor(rows, 3072)
    wh, we = tensor(3072), tensor(3072)
    mods = [SimpleNamespace(weight=w, pass_weight=True, variance_epsilon=1e-5) for w in (wh, we)]
    assert fused.supported(h, e, *mods) == args.gpu
    assert not fused.supported(h, e.float(), *mods)
    assert not fused.supported(h[:, :-1], e[:, :-1], *mods)
    native = lambda: torch.cat([rms(h, wh), rms(e, we)], -1)
    trial = lambda: fused.launch(h, e, wh, we, 1.e-5)
    info = dict(batch=rows, device=dev, cpu_rne=args.cpu_rne, differing=0, count=0, max_abs=0.)
    for step in range(8):
        h.normal_()
        e.normal_()
        if step == 1:
            h[0].zero_()
            e[-1].fill_(1.e-4)
        if step == 2:
            e[0].fill_(1)
            h[-1].mul_(1024)
        ref, out = native(), trial()
        assert out.shape == ref.shape and ref.dtype == out.dtype
        torch.testing.assert_close(ref, out, rtol=0.016, atol=1.e-5)
        info['differing'] += (out != ref).sum().item()
        info['count'] += ref.numel()
        info['max_abs'] = max(info['max_abs'], (ref.float()-out.float()).abs().max().item())
    if args.gpu:
        info.update(native_us=bench(native), trial_us=bench(trial))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            buf = trial()
        h.normal_()
        e.normal_()
        graph.replay()
        torch.testing.assert_close(native(), buf, rtol=0.016, atol=1.e-5)
        info['replay'] = 'ok'
    print(json.dumps(info), flush=True)


for rows in (1, 2, 5, 11):
    run(rows)
