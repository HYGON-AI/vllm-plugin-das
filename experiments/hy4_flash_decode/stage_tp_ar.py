# SPDX-License-Identifier: Apache-2.0
"""Opt-in TP2/TP4 decode graph collective on an isolated, hash-pinned source tree."""

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("hcu_vllm_das/models/hy_v4_flash")
PINS = {
    "model.py": "77953c83b3164e9008041e0d286003277683f6b07a187b87e59375589a587880",
    "fused_routing.py": "436921485a62f646569a9d0199cb79a6595cf86da623ee4a4c21a21ef3d2e6de",
    "hy4_n768.py": "9020fc00d40039f528c67b7d42db5ab0132b47d37a3344c111bd6849f41d76e8",
}
SHAPES = {(m, h) for m in (4, 12, 24, 32, 48, 64) for h in (1536, 3072)}


TP4_PINS = {
    "model.py": "d4ddf0c8304a06a7032980669c41324407c93461c0d1d956cbbc793d77d47423",
    "fused_routing.py": "671b5e910045da6b8645062162ef7ae1dbd0cb5823abe221794b64f5f49bdbe3",
    "hy4_n384.py": "60f65fb5240619a8b9e3425ece0314da8c083f6a426b232bd72e867750be848f",
}


def oracle_checked(row):
    # TP4 adds in a different order. Preserve the failed bitwise result and
    # qualify only a separate experiment, never a production default.
    reps = row.get("diagnostic", [])
    if [r["rep"] for r in reps] != list(range(1, 10)):
        return False
    return all(
        r["rank_consistent"] is True
        and r["elements"] == row["m"] * row["h"]
        and r["oracle"]["aiter"] == {"mismatch": 0, "max_abs": 0.0}
        and r["peer_mismatches"] == r["oracle"]["rccl"]["mismatch"]
        for r in reps
    )


def select(log, world=2, *, shapes=None):
    shapes = SHAPES if shapes is None else shapes
    import math
    import statistics

    admitted = set()
    seen = set()
    for line in log.read_text().splitlines():
        if not line.startswith('{"world":'):
            continue
        row = json.loads(line)
        pair = row["m"], row["h"]
        if (
            world not in (2, 4)
            or row["world"] != world
            or row["operations_per_graph"] != 16
            or (world == 2 and (row["exact"] is not True or row["max_abs"] != 0))
            or (world == 4 and not oracle_checked(row))
            or pair in seen
            or pair not in shapes
        ):
            raise ValueError("Unqualified collective comparison")
        seen.add(pair)
        med = {}
        for name in ("aiter", "rccl"):
            values = row["samples_us"][name]
            if len(values) != 9 or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError("Incomplete timing sample")
            med[name] = statistics.median(values)
            if med[name] != row["median_us"][name]:
                raise ValueError("Inconsistent median")
        if med["aiter"] < med["rccl"] * (0.9 if world == 4 else 1.0):
            admitted.add(pair)
    if seen != shapes or not admitted:
        raise ValueError("Require complete replay and at least one improvement")
    return tuple(sorted(admitted))


def install_ar(cfg, admitted, world):
    import hashlib
    import os
    from pathlib import Path

    import torch
    from vllm import envs
    from vllm.distributed.device_communicators import aiter_custom_all_reduce as wrapper
    from vllm.distributed.device_communicators import cuda_communicator as cuda
    from vllm.distributed.parallel_state import get_tp_group

    p = cfg.parallel_config
    spec = cfg.speculative_config
    comm = get_tp_group().device_communicator
    props = torch.cuda.get_device_properties(comm.device)
    if not (
        props.gcnArchName.split(":")[0] == "gfx938"
        and props.multi_processor_count == 64
        and p.tensor_parallel_size == world
        and p.pipeline_parallel_size
        == p.data_parallel_size
        == p.prefill_context_parallel_size
        == p.decode_context_parallel_size
        == 1
        and not (
            p.enable_expert_parallel
            or p.enable_eplb
            or p.enable_dbo
            or p.enable_elastic_ep
            or p.use_sequence_parallel_moe
        )
        and cfg.model_config.hf_text_config.model_type == "hy_v4_flash"
        and cfg.model_config.quantization == "compressed-tensors"
        and cfg.kv_transfer_config is None
        and cfg.kernel_config.moe_backend == "aiter"
        and spec is not None
        and spec.method == "dfly"
        and spec.num_speculative_tokens in (2, 3)
        and not (cfg.use_cumem_cudagraph_pool or envs.VLLM_BATCH_INVARIANT)
        and os.environ.get("AITER_AR_TRANSPORT", "ipc") == "ipc"
        and isinstance(comm, cuda.CudaCommunicator)
        and comm.world_size == world
        and comm.unique_name.split(":")[0] == "tp"
        and comm.pynccl_comm is not None
        and not comm.pynccl_comm.disabled
        and not (
            comm.aiter_ar_comm
            or comm.ca_comm
            or comm.use_aiter_ag_rs
            or comm.use_aiter_allreduce
        )
    ):
        raise ValueError("Unqualified HY4 TP communicator trial")
    from aiter.dist.device_communicators import custom_all_reduce as impl

    for mod, digest in (
        (cuda, "c4661aa7e3a393e9ea707f6bae016ed5483536cce9ed1a2b38b884c5f865ecc8"),
        (wrapper, "cd9857aecdd186c3064a5fa78fd9e9be69558d9dc1d8a0c68ee1bc615f031f87"),
        (impl, "108ea5c559a55ef7b22ade3aa7a6af50b5e9feb26d6b79177d76b3d658c98c38"),
    ):
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Require a new collective trial for {mod.__name__}")

    class GraphTP(wrapper.AiterCustomAllreduce):
        def should_custom_ar(self, inp):
            return (
                inp.dtype == torch.bfloat16
                and tuple(inp.shape) in admitted
                and inp.is_contiguous()
                and inp.device == comm.device
                and self.aiter_ca._IS_CAPTURING
                and torch.cuda.is_current_stream_capturing()
                and super().should_custom_ar(inp)
            )

        def custom_all_reduce(self, inp):
            out = super().custom_all_reduce(inp)
            if out is None:
                raise RuntimeError("Unexpected TP fallback")
            pair = tuple(inp.shape)
            if pair not in logged:
                logged.add(pair)
                print(
                    f"HY4 TP{world} captured AITER AR",
                    comm.rank_in_group,
                    pair,
                    flush=True,
                )
            return out

    logged = set()
    ar = GraphTP(comm.cpu_group, comm.device, register_graph_buffers=True)
    if ar.disabled or ar.aiter_ca.transport != "ipc":
        ar.close()
        raise ValueError("AITER IPC disabled")
    comm.aiter_ar_comm = ar
    comm.use_aiter_allreduce = True
    print(f"HY4 TP{world} graph AR trial installed", comm.device, admitted, flush=True)


def stage(src, dst, log, world=2):
    import inspect

    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Require fresh isolated trial directory")
    allowed = select(log, world)
    pins = TP4_PINS if world == 4 else PINS
    for f, digest in pins.items():
        path = src / ROOT / f
        if (
            path.resolve() != path
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Requalify {f}")
    old = "        validate_runtime(vllm_config)\n"
    body = (src / ROOT / "model.py").read_text()
    if body.count(old) != 1:
        raise ValueError("Expected one initialization site")
    body = body.replace(
        old, old + f"        install_ar(vllm_config, {allowed!r}, {world})\n"
    )
    body += "\n\n" + inspect.getsource(install_ar)
    compile(body, "model.py", "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / ROOT / "model.py").write_text(body)
    print(allowed, hashlib.sha256(body.encode()).hexdigest())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    for key in ("source", "dest", "log"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--world", type=int, choices=[2, 4], default=2)
    a = parser.parse_args()
    stage(a.source, a.dest, a.log, a.world)
