# SPDX-License-Identifier: Apache-2.0
"""Offline tests of the two adapter files used by Flash IndexPool on P16 and local D16 fills."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import importlib.util
import os
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
HELPER = REPO / "experiments/hy4_flash_share_20261212/prepare_dynamic_indexpool.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unreviewed_adapter_refused(tmp_path):
    helper = _load("prepare", HELPER)
    src = tmp_path / "_paged_mqa_mask_triton.py"
    src.write_text("unreviewed source")
    with pytest.raises(ValueError, match="Unverified"):
        helper.runtime_scalars(src)


@pytest.mark.parametrize("mode", ["compare", "compile"])
def test_indexpool_in_separate_process(tmp_path, mode):
    pytest.importorskip("torch")
    triton = pytest.importorskip("triton")
    if mode == "compile" and "hcu" not in triton.backends.backends:
        pytest.skip("requires the HCU Triton compiler")
    spec = importlib.util.find_spec("hcu_adapter")
    if spec is None:
        pytest.skip("requires the HCU adapter")
    helper = _load("prepare", HELPER)
    installed = Path(spec.origin).resolve().parent / "kernels"
    old_hashes = {name: hashlib.sha256((installed / name).read_bytes()).hexdigest()
                  for name in helper._FILES}
    if any(old_hashes[k] != h for k, (h, _) in helper._FILES.items()):
        pytest.skip("requires the deployment adapter version")
    env = dict(os.environ, TRITON_INTERPRET=str(int(mode == "compare")),
               TRITON_CACHE_DIR=str(tmp_path / "cache"), HIP_VISIBLE_DEVICES="-1",
               CUDA_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               HCU_ADAPTER_HOST="none", VLLM_PLUGINS="none")
    helper.activate(env, tmp_path)
    run = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), mode,
                          str(installed)], env=env, text=True, capture_output=True, timeout=150)
    assert run.returncode == 0, run.stdout + run.stderr
    print(run.stdout)
    for name, digest in old_hashes.items():
        assert hashlib.sha256((installed / name).read_bytes()).hexdigest() == digest


def _compare(torch, kernels):
    torch.manual_seed(37)
    for width in (512, 513, 10240, 28096, 29952, 25536, 25920, 72576, 76672, 81920):
        n = 5
        lengths = torch.tensor([0, 1, 511, 512, width], dtype=torch.int32)
        scores = torch.randn(n, width + 7, dtype=torch.float32)[:, :width]
        scores[-1, :6] = torch.tensor([float("nan"), float("inf"), -float("inf"),
                                       -0., 0., 1.])
        scores[-1, 6:512] = 1.
        # The native selector is an unchanged vendor op. Supply the exact
        # same unordered candidate set to each version of the postprocessor.
        ids = torch.randperm(512, dtype=torch.int32).repeat(n, 1)
        ids[0, :3] = torch.tensor([-1, width, width + 7])
        pitch = (width + 3) // 4 * 4
        def compute(trio):
            mask, live, top511 = trio
            out = torch.empty((n, width), dtype=torch.float32)
            mask[(n, (width + 1023) // 1024)](
                scores, lengths, out, *scores.stride(), width, 1024)
            scratch = torch.full((n, pitch), -77.0)
            offsets = torch.full_like(lengths, -1)
            live[(n, 1)](out, lengths, scratch, offsets, width, pitch, width, 4096)
            selected = torch.full((n, 511), -2, dtype=torch.int32)
            top511[(n,)](out, ids, lengths, selected, width, width)
            assert (offsets == 0).all() and (selected[0] == -1).all()
            assert torch.equal(out.masked_select(torch.arange(width) >= lengths[:, None]),
                               torch.zeros(n * width - int(lengths.sum())))
            return out.view(torch.int32), scratch.view(torch.int32), selected
        baseline, actual = map(compute, kernels)
        assert all(torch.equal(x, y) for x, y in zip(baseline, actual))
    print("Mask, score remapping and Top511 agree bit-for-bit across ten layouts")


def _compile(torch, kernels):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import create_function_from_signature, compute_cache_key
    from unittest.mock import patch
    from hcu_vllm_das.models.hy_v4_flash import compressed_indexer as plugin

    config = NS(additional_config=dict(hyv4_flash_dynamic_indexpool=True,
                                       hy4_flash_supernode16=True),
                kv_transfer_config=NS(kv_role="kv_producer"),
                parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1,
                    prefill_context_parallel_size=16, pipeline_parallel_size=1,
                    decode_context_parallel_size=1, enable_expert_parallel=True))
    with patch.object(plugin, "is_hcu_platform", return_value=True):
        plugin._check_dynamic_indexpool(config)
        config.kv_transfer_config.kv_role = "kv_consumer"
        with pytest.raises(ValueError):
            plugin._check_dynamic_indexpool(config)
    target = GPUTarget("hcu", "gfx938", 64)
    backend = triton.backends.backends["hcu"].compiler(target)
    f = torch.zeros(4)
    i = torch.zeros(4, dtype=torch.int32)
    # Widths observed in the 1200-request variable run plus misaligned cases.
    widths = (10240, 10560, 10880, 11520, 11840, 12160, 12480, 12800, 13120,
              21696, 21760, 22336, 24192, 24512, 25856, 25984, 26112, 26304,
              26368, 26560, 26688, 27776, 27840, 27904, 27968, 28032, 28096,
              28160, 28224, 28736, 28800, 28864, 29120, 29184, 29248, 29312,
              29376, 29440, 29504, 29568, 29632, 29696, 29824, 29888, 29952,
              513, 512, 1)
    # Local D16 prefill grows in chunks of 128 prompt tokens. The 4-way
    # compressed logits are rounded to the next 64-column page.
    widths = tuple(dict.fromkeys((*widths, *range(512, 81921, 64))))
    for index, pair in enumerate(zip(*kernels)):
        for changed, k in enumerate(pair):
            binder = create_function_from_signature(k.signature, k.params, backend)
            seen, cache = set(), {}
            for width in widths:
                args = ((f, i, f, width, 1, width, 1024),
                        (f, i, f, i, width, max(512, (width + 3) // 4 * 4), width, 4096),
                        (f, i, i, i, width, width))[index]
                bound, spec, opts = binder(*args, num_warps=4)
                seen.add(compute_cache_key(cache, spec, opts))
            print(k.__name__, "dynamic" if changed else "stock", len(seen), "JIT keys")
            assert len(seen) == (1 if changed else len(widths))
            if changed:
                options, sig, constants, attrs = k._pack_args(
                    backend, {"num_warps": 4}, bound, spec, opts)
                src = ASTSource(k, signature=sig, constexprs=constants, attrs=attrs)
                binary = triton.compile(src, target=target, options=options.__dict__)
                assert len(binary.asm["hsaco"]) > 0
                print(k.__name__, len(binary.asm["hsaco"]), "bytes gfx938")


if __name__ == "__main__":
    import torch
    from hcu_adapter.kernels import _paged_mqa_mask_triton as mask, indexer_topk_lightop as top

    stock = Path(sys.argv[2])
    assert Path(mask.__file__).resolve().parent != stock
    assert Path(top.__file__).resolve().parent != stock
    m = _load("hcu_adapter.kernels._stock_mask", stock / "_paged_mqa_mask_triton.py")
    t = _load("hcu_adapter.kernels._stock_top", stock / "indexer_topk_lightop.py")
    versions = [(a._owned_logits_mask, b._topk_live_scores, b._indexpool_top511_output)
                for a, b in ((m, t), (mask, top))]
    (_compare if sys.argv[1] == "compare" else _compile)(torch, versions)
    assert not torch.cuda.is_initialized()
