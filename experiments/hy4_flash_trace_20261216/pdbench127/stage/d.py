#!/usr/bin/env python3
"""127-only opt03tail D launcher. Invoked by the owner after the P role exits."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
SOURCE = Path("/home/chenhw5/hy4_project/hy4_flash_pd_20261213/review_20261216/role_bench/long_context")
HASHES = {
    "launch.py": "d681001037680b715450fea70273c697c5c4c577cff55cca799db8fa925cefb4",
    "reference.json": "70c96cf5361f726db8c22149c434b9dc588fff242678e791aeb6c25a79b1f5a1",
}
EXTRA = {k: "1" for k in (
    "HCU_HY4_FLASH_FAST_TEXT_MROPE", "HCU_HY4_FLASH_TUNE_IHC_PRE",
    "HCU_HY4_FLASH_LL_SKIP_OUTPUT_ZERO", "HCU_HY4_FLASH_D_H32",
    "HCU_HY4_FLASH_D_SWA_K512", "HCU_HY4_FLASH_D_FUSED_SWA",
    "HCU_HY4_FLASH_FUSED_DP_MASK", "HCU_HY4_FLASH_LL_FLAT_ACTIVATION",
    "VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL",
)}


def load_baseline():
    for name, digest in HASHES.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Recheck changed baseline {name}")
    spec = importlib.util.spec_from_file_location("opt03_role", SOURCE / "launch.py")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.verify_sources()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import serve_role
    ref = baseline.REFERENCE['roles']['d']['argv']
    ref[ref.index('--tokenizer')+1]=str(Path(__file__).resolve().parents[1]/'ref_tokenizer')
    for name in ('--max-num-batched-tokens', '--max-num-scheduled-tokens'):
        ref[ref.index(name)+1]=os.environ.get('HY4_D_BUDGET','128')
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    a = parser.parse_args()
    if not a.run_dir.is_absolute():
        parser.error("--run-dir must be an absolute path")
    base = load_baseline()
    root = a.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    from cold import OLD, allocate
    cache = allocate("d",root)
    current = base.REFERENCE["roles"]["d"]
    current["argv"] = [v.replace(OLD,str(cache)) for v in current["argv"]]
    current["environment"] = {k:v.replace(OLD,str(cache)) if isinstance(v,str) else v
                              for k,v in current["environment"].items()}
    leaf = "cli_check" if a.check_only else "local_d"
    work = root / leaf
    if work.exists():
        parser.error(f"Use a fresh directory, {work} already exists")
    os.environ.update(EXTRA, NO_PROXY="*", no_proxy="*")
    for key in list(os.environ):
        if key.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            os.environ.pop(key)
    if not a.check_only:
        for alias in ("services", "state.json"):
            if os.path.lexists(root / alias):
                parser.error(f"Refusing to replace {root / alias}")
        (root / "services").symlink_to("local_d/services", target_is_directory=True)
        (root / "state.json").symlink_to("local_d/services/d16/state.json")
    plan = dict(version="opt03tail", role="d", extra_env=EXTRA, wrapper_pid=os.getpid(),
                runtime=str(work), argv=base.expected("d", work, a.check_only))
    (root / f"{leaf}_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(dict(launcher=os.getpid(), run=str(work), check=a.check_only)), flush=True)
    # The verified production wrapper installs SIGTERM/SIGINT handlers, creates
    # its own child process group, then waits for orderly worker teardown.
    # Standalone decode includes genuine, chunked prefill. Do not specialize
    # a new IndexPool for every growing sequence length during this phase.
    src=Path('/home/chenhw5/vllmhcu033/experiments/hy4_flash_share_20261212/prepare_dynamic_indexpool.py')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest!='4bfc64e67b65cdb94b9f58055035a6d1db58bb54e737cd238ea5fd10fae37527':
        raise ValueError("Recheck the IndexPool helper")
    spec=importlib.util.spec_from_file_location('hy4_d_dynamic_indexpool',src)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.activate(os.environ, root)
    kernels = Path(os.environ['PYTHONPATH'].split(os.pathsep)[0])/'hcu_adapter'/'kernels'
    meta = dict(helper=digest,role='d',dynamic_scalars=True,
                sources={name:hashlib.sha256((kernels/name).read_bytes()).hexdigest()
                         for name in helper._FILES})
    (root/'dynamic_indexpool.json').write_text(json.dumps(meta,indent=2))
    base.run("d", work, a.check_only)


if __name__ == "__main__":
    main()
