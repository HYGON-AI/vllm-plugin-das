# SPDX-License-Identifier: Apache-2.0
"""Isolate row masking, route calibration and static placement on EP8 decode."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from stage_d8_peer import LIB, ROOT, change, checked
from stage_mega98 import BINARY, OWNER

PINS = {
    "core_moe.py": "11ff9d544aacd39ac4b6a2ef9461357af26e5ef39519a86c652475ae5f5b81aa",
    "model.py": "68c79e3dc11a79a6b5f7d128c03a1bc5878ef6e964e3fa29337a2d7398a17a6e",
    "deepep1536_phase.py": "48409f0a2bbf542358be37cb0c2fa125ea2e2e45e009c9dd83d539eae93c097b",
    "flash_static.py": "34970fa126ad15110ca79e13c9c4fdf0d68d66cb2d9b0b661606c71ba168a862",
    "flash_static_routing.py": "b3c281a1d65802a94cd05de346a5bf7c2fbef19014fed145e27ad5ba71ee048f",
    "flash_static_calibration.py": "fc179f46690cb4daedae9a436593601945665370fc4cdd72fd600dc357930fe3",
    "deepep1536_w4a8_moe.py": OWNER,
}
LAUNCH = {
    "sm98ops": "c1ecc1dd6d27cb2d0e426f3336f81d18277f132c69521bd87f50daff2d18596e",
    "sm98longops": "fd2bc644a83758f588bbbe87f8a2e91d6d352a8a324be29e741fa1cdc963735b",
}


def patch_phase(s):
    s = change(
        s,
        "        mask = torch.ones((), dtype=torch.bool, device=runner.device)",
        """        from .ep8_live import refresh
        if os.getenv("HY4_EP8_LIVE")!="1" or len(methods)!=41:
            raise RuntimeError("Require row-aware EP8 with 41 routed layers")
        mask = torch.ones((128,1), dtype=torch.bool, device=runner.device)
        print("EP8_LIVE_BOUND",runner.dp_rank,len(methods),flush=True)""",
    )
    s = change(s, "mask.ndim != 0:", "mask.shape != (128,1):")
    s = change(s, "mask.fill_(batch.num_reqs > 0)", "refresh(mask,batch)")
    return change(
        s,
        "    if (active.shape != () or active.dtype != torch.bool",
        """    if active.ndim==2:
        if (active.shape != (128,1) or active.dtype != torch.bool or x.shape[0]>128
            or any(t.device!=x.device for t in (active,weights,ids))):
            raise ValueError("Invalid fallback EP8 input")
        real=active[:x.shape[0]]
        return (torch.where(real,x,0),torch.where(real,weights,0),torch.where(real,ids,-1))
    if (active.shape != () or active.dtype != torch.bool""",
    )


def patch_static(s):
    s = change(
        s,
        "    else:\n        ep_size = EP",
        """    elif p.data_parallel_size==8:
        from .ep8_live import check_scope
        check_scope(cfg)
        ep_size=8
        target=(1,8,'deepep_low_latency','deep_gemm',None)
    else:
        ep_size = EP""",
    )
    s = change(
        s,
        "        self.registered = set()",
        """        self.registered = set()
        self.probe=None
        if self.role=="d" and os.getenv("HY4_EP8_LIVE")=="1":
            from .ep8_live import Samples
            self.probe=Samples(self.counts)""",
    )
    s = change(
        s,
        "        return self.counts[layer_index - 1]",
        """        if self.probe is not None:
            return self.probe.layer(layer_index)
        return self.counts[layer_index - 1]""",
    )
    return change(
        s,
        "            return self.counts.detach().cpu().clone()",
        """            if self.probe is not None:
                if marker=="begin":
                    self.probe.start()
                else:
                    self.probe.store(self.folder,self.rank)
            return self.counts.detach().cpu().clone()""",
    )


def patch_router(s):
    return change(
        s,
        "    if recording_for(config):",
        """    if decoder and config.parallel_config.data_parallel_size==8:
        if not getattr(method,"_runner_owned",False) or hasattr(method,"_ep8_ready"):
            raise RuntimeError("DP8 placement needs an unbound native runner")
        method._ep8_ready=True
        if recording_for(config):
            gpu=torch.device("cuda",torch.cuda.current_device())
            method._ep8_counter=get_counter(config,layer,gpu)
        else:
            row=placement_for(config,layer)
            if row is None or sorted(row)!=list(range(512)):
                raise ValueError("Invalid DP8 expert permutation")
            # Store logical -> physical on the dispatch owner. Do not wrap the
            # router, as the checkpoint loader already uses the same inverse.
            method._ep8_row=row
        return
    if recording_for(config):""",
    )


def patch_method(s):
    s = change(
        s,
        "            plan = torch.arange(512, dtype=torch.long, device=x.device)",
        """            row=getattr(self,"_ep8_row",None)
            plan=(torch.arange(512, dtype=torch.long, device=x.device) if row is None else
                  torch.tensor(row,device=x.device,dtype=torch.long))
            self._wire_plan=plan
            mode="count" if hasattr(self,"_ep8_counter") else ("move" if row is not None else "keep")
            print("EP8_LIVE_MODE",ep,layer.layer_name,mode,flush=True)""",
    )
    s = change(
        s,
        "                self._identity = plan",
        "                # The same plan belongs to eager and captured execution.",
    )
    s = change(
        s,
        "                rows = active.expand(x.shape[0], 1)",
        """                if active.shape!=(128,1):
                    raise RuntimeError("Missing DP8 per-row activity mask")
                rows=active[:x.shape[0]]
                if hasattr(self,"_ep8_counter"):
                    from .ep8_live import logical_counts
                    logical_counts(self._ep8_counter,topk_ids,rows)""",
    )
    s = change(s, "wire=(rows, self._identity)", "wire=(rows, self._wire_plan)")
    return change(
        s,
        "        if self._verified_backend == 'deepep':",
        """        if hasattr(self,"_ep8_row"):
            from .ep8_live import physical
            topk_ids=physical(topk_ids,self._wire_plan)
        if hasattr(self,"_ep8_counter") and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Calibration would be missing some captured routes")
        if self._verified_backend == 'deepep':""",
    )


def patch_calibration(s):
    s = change(
        s, '(role == "d" and ep_size != 16)', '(role == "d" and ep_size not in (8,16))'
    )
    return change(s, "EP4/EP8/EP16 or D EP16", "EP4/EP8/EP16 or D EP8/EP16")


def patch_cli(s):
    s = change(
        s,
        '    p.add_argument("--ep8-tail", type=int, choices=(3,5), default=5)',
        """    p.add_argument("--ep8-tail", type=int, choices=(3,5), default=5)
    placement=p.add_mutually_exclusive_group()
    placement.add_argument("--ep8-count",action="store_true")
    placement.add_argument("--ep8-map",type=Path)""",
    )
    return change(
        s,
        '    if dp == 1:\n        cfg["hy4_flash_text_apc_trial"]',
        """    env["HY4_EP8_LIVE"]="1"
    if args.ep8_count:
        if args.profile or args.ep8_map is not None:
            raise ValueError("Use an independent calibration service")
        counts=root/"routes"
        counts.mkdir()
        cfg["hy4_flash_static_eplb"]={"role":"d","record_dir":str(counts)}
    if args.ep8_map is not None:
        source=args.ep8_map.resolve(strict=True)
        raw=source.read_bytes()
        local=root/"map.json"
        with local.open("xb") as fh:
            fh.write(raw)
        cfg["hy4_flash_static_eplb"]={"role":"d","expert_map_path":str(local),
                                    "sha256":hashlib.sha256(raw).hexdigest()}
    if dp == 1:
        cfg["hy4_flash_text_apc_trial"]""",
    )


PATCHES = {
    "deepep1536_phase.py": patch_phase,
    "flash_static.py": patch_static,
    "flash_static_routing.py": patch_router,
    "deepep1536_w4a8_moe.py": patch_method,
    "flash_static_calibration.py": patch_calibration,
}


def stage(work):
    source = work / "sm98"
    checked(source / LIB, BINARY)
    original = {
        name: checked(source / ROOT / name, digest).decode()
        for name, digest in PINS.items()
    }
    patched = {name: fn(original[name]) for name, fn in PATCHES.items()}
    patched["ep8_live.py"] = Path(__file__).with_name("ep8_live.py").read_text()
    for name, code in patched.items():
        compile(code, name, "exec")
    scripts = {}
    for old, pin in LAUNCH.items():
        new = old.replace("sm98", "lr98")
        code = patch_cli(checked(work / (old + "_candidate.py"), pin).decode())
        compile(code, new, "exec")
        shell = (work / ("go" + old + ".sh")).read_text()
        shell = change(shell, "$PWD/sm98", "$PWD/lr98")
        scripts["go" + new + ".sh"] = change(
            shell, " " + old + "_candidate.py ", " " + new + "_candidate.py "
        )
        scripts[new + "_candidate.py"] = code
    for name in ["lr98", *scripts]:
        if (work / name).exists() or (work / name).is_symlink():
            raise FileExistsError(name)
    with TemporaryDirectory(dir=work) as tmpdir:
        dst = Path(tmpdir) / "lr98"
        shutil.copytree(
            source,
            dst,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "triton_tmp_dir"),
        )
        for name, code in patched.items():
            path = dst / ROOT / name
            if path.is_symlink():
                raise ValueError(name)
            path.write_text(code)
        checked(dst / LIB, BINARY)
        for name, code in scripts.items():
            (dst.parent / name).write_text(code)
        for name in ["lr98", *scripts]:
            (dst.parent / name).rename(work / name)
    print("Prepared LR98 live rows and optional calibration", work / "lr98")


if __name__ == "__main__":
    stage(Path.cwd())
