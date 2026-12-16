# SPDX-License-Identifier: Apache-2.0
"""Create fresh model overlays for trusted placement and weight manifests."""

import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import torch
from vllm.model_executor.model_loader.weight_cache.daemon import WeightCacheDaemon
from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def origin(name):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise ValueError(f"Package missing: {name}")
    return Path(spec.origin).resolve(strict=True)


def package_file(name, key):
    root = origin(name).parent
    path = (root / key).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Dependency outside {name} package")
    return path


def plugin_file(key):
    if key.startswith("@deepgemm/"):
        return package_file("deepgemm", key.removeprefix("@deepgemm/"))
    if key.endswith("vllm_hcu/model_executor/layers/quantization/slimquant_w4a8.py"):
        return origin("hcu_vllm_das.quantization.slimquant_w4a8")
    for name in ("hcu_vllm_das", "triton_tmp_dir", "vllm_hcu"):
        if name + "/" in key:
            relative = key.split(name + "/", 1)[1].removesuffix(".py")
            if not all(part.isidentifier() for part in relative.split("/")):
                raise ValueError(f"Invalid module path: {relative}")
            # Some Triton modules live in a namespace package without __init__.py.
            return origin(name + "." + relative.replace("/", "."))
    raise ValueError(f"Unrecognized dependency: {key}")


def decode(config):
    identity = config["hcu_minimax_decode_weight_identity"]
    methods = {
        "daemon_init": WeightCacheDaemon.__init__,
        "daemon_load": WeightCacheDaemon.load_model,
        "daemon_export": WeightCacheDaemon._handle_get_state,
        "ipc_build": IpcModelLoader._build_model,
        "ipc_fetch": IpcModelLoader._fetch_entries,
    }
    for key, method in methods.items():
        actual = hashlib.sha256(inspect.getsource(method).encode()).hexdigest()
        if identity["native_ipc"][key] != actual:
            raise ValueError(f"Review changed IPC implementation before rebuilding: {key}")
    paths = [plugin_file(key) for key in identity["weight_sources"]]
    identity.update(weight_sources={str(p): digest(p) for p in paths},
                    torch=str(torch.__version__), cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI))


def prefill(config):
    quant = config["quantization_config"]
    old = quant.pop("hcu_weight_cache_identity")
    if old["schema"] != "minimax31-weight-contract-v2":
        raise ValueError("Unsupported cache contract")
    effective = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    deps = old["weight_dependencies"]
    runtimes = {}
    for name in ("lightop", "deepgemm", "flash_mla"):
        root = origin(name).parent
        runtimes[name] = dict(root=str(root), python_sha256=digest(root / "__init__.py"),
                              native={p.name: digest(p) for p in sorted(root.glob("*.so"))})
    storage = old["storage_abi"].copy()
    libraries = {k: digest(package_file("torch", k)) for k in storage["torch_storage_binaries"]}
    storage.update(python=sys.version, torch_version=metadata.version("torch"),
                   torch_import_origin=str(origin("torch")), safetensors_version=metadata.version("safetensors"),
                   torch_storage_binaries=libraries, vllm_C_abi_sha256=digest(package_file("vllm", "_C.abi3.so")))
    quant["hcu_weight_cache_identity"] = {
        "schema": old["schema"],
        "effective_config_sha256": hashlib.sha256(effective.encode()).hexdigest(),
        "parallel_weight_layout": old["parallel_weight_layout"],
        "native_key": {**old["native_key"], "vllm_version": metadata.version("vllm")},
        "weight_dependencies": {
            "plugin": {k: digest(plugin_file(k)) for k in deps["plugin"]},
            "vllm": {k: digest(package_file("vllm", k.removeprefix("vllm/"))) for k in deps["vllm"]},
        },
        "storage_abi": storage,
        "runtime_packages": runtimes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["prefill", "decode-target", "decode-draft"])
    parser.add_argument("template", type=Path, help="Reviewed model directory with valid placement")
    parser.add_argument("output", type=Path, help="Parent for a new per-role directory")
    args = parser.parse_args()
    source = args.template.resolve(strict=True)
    dest = args.output.resolve() / args.role
    if dest.is_relative_to(source):
        parser.error("Keep the overlay separate from the template")
    config = json.loads((source / "config.json").read_text())
    if args.role == "prefill":
        prefill(config)
    else:
        decode(config)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    files = set(index["weight_map"].values())
    if not files or any(Path(f).name != f or not (source / f).is_file() for f in files):
        raise ValueError("Missing or invalid weight shard")
    dest.mkdir(parents=True)
    for path in source.iterdir():
        if not path.name.startswith("config."):
            (dest / path.name).symlink_to(path)
    out = dest / "config.json"
    out.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(args.role, len(files), digest(out))


if __name__ == "__main__":
    main()
