"""Run one short customer-kit streaming probe per role and check metric availability."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


def endpoint(value):
    url = urlsplit(value)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise argparse.ArgumentTypeError("Provide an HTTP or HTTPS endpoint")
    return value.rstrip("/")


def load_kit(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("pdbench", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the customer kit from {path}")
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    return kit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="Customer pdbench.py path")
    parser.add_argument("--p", type=endpoint, required=True, help="Prefill server base URL")
    parser.add_argument("--d", type=endpoint, required=True, help="Decode server base URL")
    parser.add_argument("--model", required=True, help="Served model name")
    args = parser.parse_args()
    endpoints = {"p": args.p, "d": args.d}
    hosts = ["localhost", "127.0.0.1"]
    hosts.extend(urlsplit(url).hostname for url in endpoints.values())
    for var in ("no_proxy", "NO_PROXY"):
        os.environ[var] = ",".join(hosts)

    kit = load_kit(args.kit)
    kit.select_profile("hy4-flash-256k")
    for role, url in endpoints.items():
        readiness = kit.probe_server(url, args.model)
        metrics = kit.scrape(url + "/metrics", kit.HIT + kit.SPEC + kit.PRE)
        result = {
            "role": role,
            "probe": readiness,
            "metrics_present": [key for key, value in metrics.items() if value is not None],
        }
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
