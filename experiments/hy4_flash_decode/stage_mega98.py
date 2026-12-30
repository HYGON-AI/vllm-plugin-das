# SPDX-License-Identifier: Apache-2.0
"""Stage the private gfx938 EP8 LDS experiment and its native-metadata control."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from stage_d8_peer import LIB, ROOT, change, checked
from stage_ep8_shared import PEER
from stage_mega94 import NEW as REFERENCE

BINARY = "fb6a5e496fb20305d45152ce8938842d9c07bca8c74ef3210733578658f42726"
OWNER = "9c127f42ed8f69d01019e6fc7dee594a6e8e4236caa50b67d08f4e3475908325"
NORMALIZED = "c64af636a32dbffc0425ed1d11efbd28590e421aabb14cf246bbf7a40c2b0961"
WRAPPERS = {
    "__init__.py": "d9978459a0a95a855bbc92c6ecdbe77aca61369327706ec65aca373e4201d4e3",
    "_w4a8_hang_fix.py": "2ba1cc681eccc20db5453a719df67dfaa1d8c1243f53ac40db6b1bc053de31c6",
    "_w4a8_mls.py": "69c130cb9f56b3006250cc18f2ff21d7782e26a61b073ca0173242534adf0060",
    "mega_moe.py": "b5cac268f93108addfdc66a2ef6d2933496534ac220cbbb2a43c29cae09190fd",
}
SCRIPTS = {
    "sm94ops": (
        "6503a4d61e0743385c48fa4d2e00b7289f97795f335d5891b8882b5f1d9959ba",
        "527a8ce80cd75559ef4b5998940ea1b607091c0918bf6dc3763dacc2065ec565",
    ),
    "sm94longops": (
        "e44d106d906a91f3391b9a193ae2104430b6279a66fcbeb98a9a5634a6d09309",
        "f8254734a8fc616e682aae940695d86a1cf0181b63222f29c1ab8344551b7b75",
    ),
}
BIND = "        self.mega=mega"
EXTRA = """        if getattr(_C,'hy41_lds97',False) is not True:
            raise RuntimeError('Missing LDS implementation')
        if any(os.getenv(k)!=v for k,v in {
            "DG_HY41_EP8_TAIL":os.environ["HY4_EP8_TARGET"],"DG_HY41_EP8_COOP_A":"1",
            "DG_HY41_EP8_DIRECT":"1","DG_W4A8_MLS_DECODE_BF16":"1"
        }.items()):
            raise RuntimeError('Unexpected EP8 configuration')
        self._trial_tail=os.environ["HY4_EP8_TARGET"]
        if self._trial_tail not in ("3","5"):
            raise RuntimeError("Invalid EP8 target")
        self._probe_rank=ep.rank_in_group
        self._probe_layer=layer.layer_name
        self.mega=mega"""
MARK = """                from .ep8_tail_checks import capture
                capture(self._probe_rank,self._probe_layer,n)
                print("EP8_D98_CAPTURE",n,flush=True)"""
VERIFY = """        if plan is None:
            raise RuntimeError("Mapped route check required for LDS dispatch")
        from .ep8_tail_checks import qualify
        qualify(self,ep,plan,x,logical,weights)
        self.logged=True"""


def replace_runtime(code):
    # Permit the original machine's absolute prefix to differ. The new loader
    # resolves from this copy and checks both ABI and binary bytes.
    path = code.partition("_C.__file__ == '")[2].partition("'")[0]
    if not Path(path).is_absolute() or not path.endswith("/sm94/" + str(LIB)):
        raise ValueError("Unknown loader")
    body = change(code, path, "@PINNED_LIB@")
    if hashlib.sha256(body.encode()).hexdigest() != NORMALIZED:
        raise ValueError("Review baseline loader and validation code")
    resolved = f"str(Path(__file__).resolve().parents[3] / {str(LIB)!r})"
    for old, new in (
        ("'@PINNED_LIB@'", resolved),
        (REFERENCE, BINARY),
        (BIND, EXTRA),
        ("get('DG_HY41_EP8_TAIL')=='3'", "get('DG_HY41_EP8_TAIL')=='5'"),
        ("n in (6,12,24,36,48)", "n in (6,12,18,24,30,36,42,48)"),
        ('                print("EP8_D94_CAPTURE",n,flush=True)', MARK),
        ("        self.logged=True", VERIFY),
    ):
        body = change(body, old, new)
    # Keep the target fixed during capture and production dispatch. Compare
    # both routes only inside the untimed, process-local probe.
    body = change(
        body,
        "    def verify(self,ref,plan=None):",
        """    def verify(self,ref,plan=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Qualification requires an eager warm-up")
        try:
            os.environ["DG_HY41_EP8_TAIL"]="5"
            return self._verify_variants(ref,plan)
        finally:
            os.environ["DG_HY41_EP8_TAIL"]=self._trial_tail

    def _verify_variants(self,ref,plan=None):""",
    )
    body = change(
        body,
        "                from .ep8_tail_checks import capture",
        """                if os.environ.get("DG_HY41_EP8_TAIL") != self._trial_tail:
                    raise RuntimeError("Wrong variant in captured graph")
                from .ep8_tail_checks import capture""",
    )
    compile(body, "d8mega.py", "exec")
    return body


def launcher(code, shared):
    if not shared:
        code = change(
            code,
            'HY41_D8_LOCAL_SUM="1",HCU_HY4_FLASH_DP_METADATA_SHM="1"',
            'HY41_D8_LOCAL_SUM="0",HCU_HY4_FLASH_DP_METADATA_SHM="0"',
        )
    before = '    if args.profile:\n        env["HIP_GRAPH_ACCUMULATE_DISPATCH"]="0"'
    result = change(
        code,
        before,
        """    if args.budget!=128 or args.seqs!=8:
        raise ValueError("EP8 MLS trial requires capacity 128 and 8 sequences per DP")
    checks=root/"dispatch_checks"
    checks.mkdir()
    env.update(HY4_EP8_CHECK_ROOT=str(checks),DG_HY41_EP8_TAIL=str(args.ep8_tail),DG_HY41_EP8_COOP_A="1",DG_HY41_EP8_DIRECT="1",DG_W4A8_MLS_DECODE_BF16="1")
"""
        + before,
    )
    result = change(
        result,
        '    p.add_argument("--dp8-engram", action="store_true")',
        """    p.add_argument("--dp8-engram", action="store_true")
    p.add_argument("--ep8-active", type=int, choices=(1,2,3,4,5,6,7,8), default=8)
    p.add_argument("--ep8-tail", type=int, choices=(3,5), default=5)""",
    )
    result = change(
        result,
        '"--max-num-active-seqs", str(args.seqs)',
        '"--max-num-active-seqs", str(args.ep8_active)',
    )
    result = change(
        result,
        "env.update(HY4_EP8_CHECK_ROOT=",
        "env.update(HY4_EP8_TARGET=str(args.ep8_tail),HY4_EP8_CHECK_ROOT=",
    )
    compile(result, "candidate.py", "exec")
    return result


def stage(work):
    src = work / "sm94"
    alt = work.parent / "peer30/s9libs/d98/dg98"
    checked(src / LIB, REFERENCE)
    checked(src / ROOT / "deepep1536_w4a8_moe.py", OWNER)
    checked(src / ROOT / "flash_dp_metadata.py", PEER)
    for directory in src, alt:
        for file, pin in WRAPPERS.items():
            checked(directory / LIB.parent / file, pin)
    lib = checked(alt / LIB, BINARY)
    f = ROOT / "d8mega.py"
    if (src / f).resolve() != src / f:
        raise ValueError("Refusing to update indirect loader")
    patched = replace_runtime((src / f).read_text())
    scripts = {}
    for template, (cpp, sh) in SCRIPTS.items():
        code = checked(work / (template + "_candidate.py"), cpp).decode()
        shell = checked(work / ("go" + template + ".sh"), sh).decode()
        shell = change(shell, "$PWD/sm94", "$PWD/sm98")
        shell = change(shell, "DG_HY41_EP8_TAIL=3 ", "DG_HY41_EP8_TAIL=5 ")
        for shared in (True, False):
            tag = template.replace("sm94", "sm98")
            if not shared:
                tag = tag.replace("ops", "native")
            scripts[tag + "_candidate.py"] = launcher(code, shared)
            scripts["go" + tag + ".sh"] = change(
                shell, " " + template + "_candidate.py ", " " + tag + "_candidate.py "
            )
    for name in ("sm98", *scripts):
        dest = work / name
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(dest)
    with TemporaryDirectory(dir=work) as stage:
        tmp = Path(stage)
        dst = tmp / "sm98"
        shutil.copytree(
            src,
            dst,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "triton_tmp_dir", "*.pyc"),
        )
        with (dst / ROOT / "ep8_tail_checks.py").open("x") as file:
            file.write(Path(__file__).with_name("ep8_tail_checks.py").read_text())
        (dst / LIB).unlink()
        (dst / LIB).write_bytes(lib)
        (dst / LIB).chmod(0o755)
        (dst / f).write_text(patched)
        for name, body in scripts.items():
            (tmp / name).write_text(body)
        checked(dst / LIB, BINARY)
        checked(src / LIB, REFERENCE)
        dst.rename(work / "sm98")
        for name in scripts:
            (tmp / name).rename(work / name)
    print("Prepared EP8 LDS trial", work / "sm98")


if __name__ == "__main__":
    stage(Path.cwd())
