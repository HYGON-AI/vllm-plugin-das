#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a fresh rpc or fastids gate candidate. Never starts a server."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FILE = Path("hcu_vllm_das/models/hy_v4_flash/sigmoid_gate.py")
GATE = "4728681d49aacf8fac59f4c6751f55d968fd2c8930f958c70124916381ca2397"
CANDIDATE = "b3094ea268e256e303316dd272334cb7949d16049997df734f47a1dd3c04ad5e"
PROBE = "6fd804fc9250cdff5fb95cb573651110ff08d4510f299fb605ed21dfd9e18b97"
PATCHED = "85fad8548153a2835cd5872554f02d77b331e6ebeea319137af57a6719ad76b5"
EXPECTED = {"core_moe.py": "11ff9d544aacd39ac4b6a2ef9461357af26e5ef39519a86c652475ae5f5b81aa",
            "fused_routing.py": "259866a0e8e8296954166a4bced50dd26eb7eb847c78e4c811be43e39724beb3"}
VARIANTS = {"rpc": ("rpc",), "fastids": ("rpc", "array")}
CHECKS = [(layer, n, scale) for layer, scale in ((1, 3.998), (20, 1.0))
          for n in (10220, 10210, 10218, 10222, 10212)]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_report(report):
    require(report["complete"] and report["arch"].split(":")[0] == "gfx938" and report["cu"] == 64,
            "Incomplete or wrong GPU qualification")
    require(report["candidate_sha"] == CANDIDATE and report["source_sha"] == GATE
            and report["probe_sha"] == PROBE, "Unrecognized probe or candidate")
    cases = report["cases"]
    require([(c["layer"], c["rows"], c["scale"]) for c in cases] == CHECKS, "Wrong test cases")
    for c in cases:
        require([d["case"] for d in c["checks"]] == ["projected", "ties", "nonfinite"]
                and all(d["diff_expert_ids"] == d["diff_weights"] == 0 for d in c["checks"]),
                "ID or weight mismatch")
        a, b = c["median_ms"]["base"], c["median_ms"]["reload_w1"]
        require(0 < b < a and math.isfinite(a), "Not faster across all synthetic probes")


def validate_source(p4, src, variant):
    m = read(p4 / "base/source.json")
    files = {**m["unchanged"], **m["overlay"]}
    for key in VARIANTS[variant]:
        files.update(read(p4 / "overlays" / (key + ".json")))
    require(files[FILE.as_posix()] == GATE, "Wrong producer version")
    for name, digest in EXPECTED.items():
        require(files[(FILE.parent / name).as_posix()] == digest, "Unexpected " + name)
    for name, digest in files.items():
        path = src / name
        require(path.resolve() == path and src in path.parents, "Unsafe source layout")
        if path.name in ("mqa_rank_adapter.py", "mqa_rank_top511.py"):
            # The paired native build can change the binary fingerprint only.
            # serve.py verifies both files against the loaded binaries.
            continue
        require(sha(path) == digest, "Source mismatch " + name)
    return len(files)


def render(src):
    require(sha(src / FILE) == GATE and sha(HERE / "candidate.py") == CANDIDATE,
            "Changed input source")
    source = (src / FILE).read_text().replace("def flash_sigmoid_gate(", "def _original_gate28(")
    out = source + "\n\n" + (HERE / "candidate.py").read_text()
    require(sha256(out.encode()).hexdigest() == PATCHED, "Unexpected generated code")
    compile(out, str(FILE), "exec")
    return out


def launcher(p4, variant):
    # Keep the existing launcher and all its validation, changing exactly
    # one entry of the expected source manifest for this isolated overlay.
    text = (p4 / "serve.py").read_text()

    def replace(before, after):
        nonlocal text
        require(text.count(before) == 1, "Launcher format changed: " + before)
        text = text.replace(before, after)

    anchor = "from base.check_env import check_mqa"
    replace(anchor, f"sys.path.insert(0, {str(p4)!r})\n" + anchor)
    anchor = "    for rel,checksum in expected.items():"
    replace(anchor, f"""    require(variant == {variant!r}, 'Wrong routing overlay variant')
    gate = {FILE.as_posix()!r}
    require(expected[gate] == {GATE!r}, 'Unexpected routing baseline')
    expected[gate] = {PATCHED!r}
""" + anchor)
    anchor = "    check_src(src,args.variant)"
    replace(anchor, anchor + """
    env['HCU_HY4_FLASH_ROUTE28']='1' if args.route28 else '0'""")
    anchor = "    p.add_argument('--start',action='store_true')"
    replace(anchor, "    p.add_argument('--route28',action='store_true')\n" + anchor)
    compile(text, "serve_route28.py", "exec")
    return text


def stage(p4, src, out, variant, report=None):
    src, p4 = src.resolve(strict=True), p4.resolve(strict=True)
    require(not out.exists() and not out.is_symlink(), "Use a new output directory")
    out = out.resolve()
    require(src not in out.parents and p4.parents[2] not in out.parents,
            "Place the new output outside the source tree and repository")
    count = validate_source(p4, src, variant)
    source = render(src)
    wrapper = launcher(p4, variant)
    if report is not None:
        require(sha(HERE / "probe_router28.py") == PROBE, "Changed probe")
        validate_report(read(report))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".route28-") as tmp:
        build = Path(tmp) / "result"
        target = build / "src"
        shutil.copytree(src / "hcu_vllm_das", target / "hcu_vllm_das", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        require((target / FILE).resolve() == target / FILE, "Unsafe destination")
        (target / FILE).write_text(source)
        require(sha(target / FILE) == PATCHED, "Incorrect staged gate")
        info = dict(variant=variant, source_manifest_entries=count, original=GATE, staged=PATCHED,
                    candidate=CANDIDATE, launcher_source=sha(p4 / "serve.py"),
                    model_verified=False, probe_report=None)
        if report is not None:
            shutil.copyfile(report, build / "qualification.json")
            validate_report(read(build / "qualification.json"))
            info["probe_report"] = sha(build / "qualification.json")
            (build / "serve_route28.py").write_text(wrapper)
            info["launcher_candidate"] = sha(build / "serve_route28.py")
        (build / "manifest.json").write_text(json.dumps(info, indent=2))
        build.rename(out)
    print(json.dumps(info, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("p4", "src", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-only", action="store_true", help="Offline, no launcher")
    mode.add_argument("--report", type=Path, help="Successful fresh probe from the same machine")
    args = p.parse_args()
    stage(args.p4, args.src, args.out, args.variant, args.report)


if __name__ == "__main__":
    main()
