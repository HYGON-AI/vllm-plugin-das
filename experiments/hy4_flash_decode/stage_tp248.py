# SPDX-License-Identifier: Apache-2.0
"""Build an isolated TP2 x DP4, EP8 DFly5 service from the verified DP8 tree."""

import shutil
import sys
from pathlib import Path

from stage_d8_peer import LIB, ROOT, change, checked
from stage_d8_tuned import PIN_CAND
from stage_decode_h16 import MEGA

PINS = {
    "core_moe.py": "11ff9d544aacd39ac4b6a2ef9461357af26e5ef39519a86c652475ae5f5b81aa",
    "ep_dfly_graph.py": "a66c4b6987df007471cfed08fb8ef4fda254d43cfe02f463427f8138ef189264",
    "engram.py": "6876893c8ad8d2e1c777071f2588b87a62e061842b8345df7c24cb758993238e",
    "engram_ep8.py": "3473121e98d8f268907bf2e7f463d54a3c645dcb555ce520ef5f65fc763419fd",
    "swa.py": "312a20c42022c92f57c5ae42228dca42b40cf62b609158885c5cf3cb3cfba117",
    "sparse_backend.py": "d56c6b4852f6651d9588eb373c50587b6c5e84262f184f84585428b1d476f440",
    "deepep1536_w4a8_moe.py": "9c127f42ed8f69d01019e6fc7dee594a6e8e4236caa50b67d08f4e3475908325",
    "bind80.py": "d161ba38c16307009918174e054463f5c81f5b12f917afbd531c5736077f37c1",
}
CLIENT = "6acc92d91f24ac24b393d806018ac86f74e4a4a1c22f6598397c7e19d661cb91"
LAUNCH = "88973dc9ece68b45ae3391d5ca426473f85d25773b556183ea8098166b280444"
ROW_SPLIT = """def local_rows(x, rank):
    # Keep all ranks participating, even for one dummy row. DFly5
    # verification uses 6 rows per request and needs no padding.
    n = x.shape[0]
    rows = (n + 1) // 2
    if n % 2:
        x = torch.nn.functional.pad(x, (0, 0, 0, 1))
    return x.narrow(0, rank * rows, rows)
"""
OPS = """# The graph is traced on an even number of rows and can later replay
# a single dummy row. Keep runtime padding and trimming behind opaque
# boundaries, with symbolic sizes tied to the original residual tensor.
@torch.library.custom_op("hy4_t2::split_rows", mutates_args=())
def split_rows(x: torch.Tensor, rank: int) -> torch.Tensor:
    part = local_rows(x, rank)
    return part.clone() if x.shape[0] % 2 == 0 else part


@split_rows.register_fake
def split_fake(x, rank):
    return x.new_empty(((x.shape[0] + 1) // 2, x.shape[1]))


@torch.library.custom_op("hy4_t2::restore_rows", mutates_args=())
def restore_rows(shard: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_gather
    n = reference.shape[0]
    if shard.shape[0] != (n + 1) // 2:
        raise ValueError("Inconsistent TP2 row count")
    result = tensor_model_parallel_all_gather(shard, dim=0)
    if result.shape[0] != 2 * shard.shape[0]:
        raise ValueError("Expected two ordered TP peers")
    return result.narrow(0, 0, n)


@restore_rows.register_fake
def restore_fake(shard, reference):
    return shard.new_empty((reference.shape[0], shard.shape[1]))
"""


def modify(files):
    def rep(file, a, b):
        files[file] = change(files[file], a, b)

    graph = "ep_dfly_graph.py"
    base = "size = 16 if os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1' else 8"
    if files[graph].count(base) != 2:
        raise ValueError("Unexpected owner count")
    files[graph] = (
        files[graph].replace(base, "size = 4").replace("DP8/EP8", "TP2/DP4/EP8")
    )
    rep(
        graph,
        "expected = dict(tensor_parallel_size=1, data_parallel_size=8,",
        "expected = dict(tensor_parallel_size=2, data_parallel_size=4,",
    )
    rep(
        "engram_ep8.py",
        "p.data_parallel_size == p.data_parallel_size_local == EP\n                and p.tensor_parallel_size == p.pipeline_parallel_size == 1",
        "p.data_parallel_size == p.data_parallel_size_local == 4\n                and p.tensor_parallel_size == 2 and p.pipeline_parallel_size == 1",
    )
    rep("engram_ep8.py", "TP1 DP8 EP8", "TP2 DP4 EP8")
    # Exchange returns all 16 heads to both ranks. Keep projections and
    # their biases replicated, and keep weight storage partitioned only by EP.
    rep(
        "engram.py",
        "self.tp_size = get_tensor_model_parallel_world_size()",
        "self.tp_size = 1 if ep_head is not None else get_tensor_model_parallel_world_size()",
    )
    rep(
        "engram.py",
        "sizes, self.tp_size, get_tensor_model_parallel_rank()",
        "sizes, self.tp_size, 0 if ep_head is not None else get_tensor_model_parallel_rank()",
    )
    rep(
        "engram.py",
        "self.rank = get_tensor_model_parallel_rank()",
        "self.rank = 0 if ep_head is not None else get_tensor_model_parallel_rank()",
    )
    rep(
        "deepep1536_w4a8_moe.py",
        "ranks == 8 and parallel.dp_size == 8 and capacity == 128",
        "ranks == 8 and parallel.dp_size == 4 and capacity == 128",
    )
    f = "core_moe.py"
    rep(
        f,
        "from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size",
        """from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed import get_tensor_model_parallel_rank
from .tp2_rows import split_rows, restore_rows""",
    )
    rep(
        f,
        "            self.tp_size = get_tensor_model_parallel_world_size()",
        """            self.tp_size = get_tensor_model_parallel_world_size()
            self._tp2_rank = get_tensor_model_parallel_rank()
            if self.tp_size != 2 or parallel.data_parallel_size != 4 or not native_ll:
                raise ValueError('Expected native TP2 DP4')
""",
    )
    rep(
        f,
        "            router_logits, _ = self.gate(flat)\n            latent, _ = self.routed_expert_down_proj(flat)",
        """            shard = split_rows(flat, self._tp2_rank)
            router_logits, _ = self.gate(shard)
            latent, _ = self.routed_expert_down_proj(shard)""",
    )
    rep(
        f,
        "            result, _ = self.routed_expert_up_proj(routed)",
        """            # Each source row returns after all its experts have combined.
            # Gather the 1536-channel result before expanding it to 3072.
            routed = restore_rows(routed, flat)
            result, _ = self.routed_expert_up_proj(routed)""",
    )
    # GateLinear and latent projections inherit tp_size even when replicated.
    # Admit only replicated parameters with the full logical shape.
    rep(
        "bind80.py",
        "from vllm.model_executor.layers.linear import UnquantizedLinearMethod",
        "from vllm.model_executor.layers.linear import UnquantizedLinearMethod, ReplicatedLinear",
    )
    rep(
        "bind80.py",
        "getattr(module,'tp_size',1)==1",
        "isinstance(module,ReplicatedLinear) and tuple(module.weight.shape)==next(v[:2] for k,v in RULES.items() if k[0]==role)",
    )
    rep(
        "swa.py",
        "p.data_parallel_size == 8 and p.enable_expert_parallel\n                and p.tensor_parallel_size == p.prefill_context_parallel_size == 1",
        "p.data_parallel_size == 4 and p.enable_expert_parallel\n                and p.tensor_parallel_size == 2 and p.prefill_context_parallel_size == 1",
    )
    # SWA has 32 real heads, DSA has 16. Initially preserve K2048
    # masking for H32 and the standard small-head route for H16.
    rep(
        "sparse_backend.py",
        "p.data_parallel_size == 8 and p.enable_expert_parallel\n                and p.tensor_parallel_size == p.pipeline_parallel_size == 1",
        "p.data_parallel_size == 4 and p.enable_expert_parallel\n                and p.tensor_parallel_size == 2 and p.pipeline_parallel_size == 1",
    )
    files["tp2_rows.py"] = "import torch\n\n" + ROW_SPLIT + "\n\n" + OPS
    return files


def candidate(code):
    code = change(code, "(tp, dp) != (1, 8)", "(tp, dp) != (2, 4)")
    code = change(code, '(1,8,True,5,"greedy")', '(2,4,True,5,"greedy")')
    code = change(
        code, '"--max-num-active-seqs", "2"', '"--max-num-active-seqs", str(args.seqs)'
    )
    return change(code, "Only DP8+EP8", "Only TP2+DP4+EP8")


def stage(work, tree="tp248"):
    if not tree.isidentifier() or tree.startswith("_"):
        raise ValueError(tree)
    old = work / "d8tuned"
    new = work / tree
    checked(old / LIB, MEGA)
    files = modify(
        {name: checked(old / ROOT / name, d).decode() for name, d in PINS.items()}
    )
    path = old / ROOT / "d8mega.py"
    if path.resolve() != path or (old / ROOT / "tp2_rows.py").exists():
        raise ValueError(path)
    files["d8mega.py"] = change(
        path.read_text(), repr(str(old / LIB)), repr(str(new / LIB))
    )
    launch = change(
        checked(work / "god8tuned.sh", LAUNCH).decode(), "$PWD/d8tuned", "$PWD/" + tree
    )
    scripts = {
        tree + "_candidate.py": candidate(
            checked(work / "d8tuned_candidate.py", PIN_CAND).decode()
        ),
        tree + "_replay.py": change(
            checked(work / "epq256_replay_big.py", CLIENT).decode(),
            "(tp,dp)==(1,8)",
            "(tp,dp)==(2,4)",
        ),
        "go" + tree + ".sh": change(
            launch, " d8tuned_candidate.py ", " " + tree + "_candidate.py "
        ),
    }
    for f in [new, *(work / name for name in scripts)]:
        if f.exists() or f.is_symlink():
            raise FileExistsError(f)
    for name, code in {**files, **scripts}.items():
        if name.endswith(".py"):
            compile(code, name, "exec")
    shutil.copytree(
        old, new, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for name, code in files.items():
        dest = new / ROOT / name
        if dest.resolve() != dest:
            raise ValueError(dest)
        dest.write_text(code)
    for name, code in scripts.items():
        with (work / name).open("x") as handle:
            handle.write(code)


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve(), *sys.argv[2:])
