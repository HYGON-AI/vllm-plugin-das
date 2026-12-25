# SPDX-License-Identifier: Apache-2.0
"""Read-only comparison of source hashes and active package paths for one role.

Run with python3 -B in the launch environment. With --offline, verify plugin
and adapter in the source bundle without importing any third-party code.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(root, manifest, pkg):
    root = root.resolve(strict=True)
    parts = manifest["files"]
    for key, expected in parts.items():
        src = (root / key).resolve(strict=True)
        require(src.is_relative_to(root), f"outside source tree {key}")
        require(sha(src) == expected, f"unexpected source {key}")
    extra = sorted(
        str(p.relative_to(root)) for p in (root / pkg).rglob("*")
        if p.is_file() and p.suffix in {".py", ".so"} and str(p.relative_to(root)) not in parts
    )
    require(not extra, f"additional modules in {pkg} {extra[:5]}")
    body = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return dict(files=len(parts), sha256=hashlib.sha256(body).hexdigest())


def origin(package):
    spec = importlib.util.find_spec(package)
    require(spec and spec.origin, f"cannot resolve {package}")
    return Path(spec.origin).resolve(strict=True).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    checks = args.checks.resolve(strict=True)
    plugin = read(checks / "plugin.json")
    adapter = read(checks / "adapter.json")
    core = read(checks / "stock.json")
    if args.offline:
        source = checks.parent / "vllm-plugin-das"
        ad = checks.parent / "adapter-das"
    else:
        main_pkg = origin("hcu_vllm_das")
        source = main_pkg.parents[2]
        require(source / "adapter_extension/src/hcu_vllm_das" == main_pkg,
                f"expected adapter_extension/src in {main_pkg}")
        ad = origin("hcu_adapter").parent
    result = dict(
        plugin=verify(source, plugin, "adapter_extension/src"),
        adapter=verify(ad, adapter, "hcu_adapter"),
    )
    require(result["plugin"]["sha256"] == plugin["source_sha256"], "plugin manifest drift")
    if not args.offline:
        vllm = origin("vllm")
        result["vllm"] = verify(vllm.parent, core, "vllm")
        result["locations"] = dict(plugin=str(main_pkg), adapter=str(ad / "hcu_adapter"),
                                   vllm=str(vllm))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
