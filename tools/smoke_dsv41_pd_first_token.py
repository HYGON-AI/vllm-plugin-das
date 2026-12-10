#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the DSV4.1 Mooncake first-token handoff on one 4P+4D node."""

import argparse
from contextlib import suppress
from datetime import datetime
from importlib import metadata
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PD_SCRIPTS = Path("/workspace/dsv41_w4a8_heads_20261127/pd_overlap")
DEFAULT_MAP = (
    DEFAULT_PD_SCRIPTS.parent
    / "eplb32_aligned_nmz18_20261127_163745.9Jr8g6/calibration/expert_map_w4a8_32k_calibrated.json"
)
FIRST_TOKEN = "hcu_first_token"
MODEL = "dsv41-flash"
HTTP = build_opener(ProxyHandler({}))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_running(children):
    for name, child, log in children:
        if child.poll() is not None:
            raise RuntimeError(f"{name} exited with {child.returncode}. See {log}")


def api_auth_headers():
    if api_key := os.environ.get("OPENAI_API_KEY"):
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def wait_for_url(url, deadline, children):
    headers = api_auth_headers() if urlsplit(url).path == "/v1/models" else {}
    request = Request(url, headers=headers)
    while time.monotonic() < deadline:
        check_running(children)
        try:
            with HTTP.open(request, timeout=2) as response:
                if response.status == 200:
                    return
        except HTTPError as error:
            error.close()
            if error.code in (401, 403):
                raise RuntimeError(f"Authentication failed for {url} (HTTP {error.code}). Check OPENAI_API_KEY.") from error
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {url}")


def check_completion(router_url, model, limit, timeout):
    prompt = f"List the first {limit + 10} positive integers in order, separated by commas."
    options = {
        "model": model,
        "prompt": prompt,
        "max_tokens": limit,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json", **api_auth_headers()}
    url = f"{router_url.rstrip('/')}/v1/completions"
    request = Request(url, data=json.dumps(options).encode(), headers=headers)
    start = time.perf_counter()
    token_ids, arrival_ms, finish_reasons = [], [], []
    marker = usage = request_id = None
    done = False

    with HTTP.open(request, timeout=timeout) as response:
        require(response.headers.get_content_type() == "text/event-stream",
                "Expected an SSE completion from Router")
        for line in response:
            arrival = (time.perf_counter() - start) * 1000
            text = line.decode("utf-8").rstrip("\r\n")
            if not text.startswith("data:"):
                continue
            data = text[5:].lstrip()
            if data == "[DONE]":
                done = True
                break
            frame = json.loads(data)
            require("error" not in frame, f"Router reported {frame.get('error')}")
            if frame.get("id") is not None:
                request_id = request_id or frame["id"]
                require(frame["id"] == request_id, "Response ID changed between P and D")
            if frame.get("usage") is not None:
                usage = frame["usage"]
            choices = frame.get("choices") or []
            require(len(choices) <= 1, "Expected one streaming choice")
            ids = (choices[0].get("token_ids") or []) if choices else []
            require(isinstance(ids, list) and all(type(i) is int for i in ids),
                    f"Invalid output token IDs: {ids}")
            if FIRST_TOKEN in frame:
                require(marker is None and not token_ids and len(ids) == 1,
                        "Expected the P marker once on the first generated token")
                marker = frame[FIRST_TOKEN]
                require(isinstance(marker, dict) and marker.get("version") == 1
                        and marker.get("token_id") == ids[0]
                        and type(marker.get("prompt_tokens")) is int
                        and marker["prompt_tokens"] > 0,
                        "P marker and returned token ID disagree")
            if ids:
                require(marker is not None, "First generated token lacked the P marker")
                token_ids.extend(ids)
                arrival_ms.extend([arrival] * len(ids))
            if choices and choices[0].get("finish_reason") is not None:
                finish_reasons.append(choices[0]["finish_reason"])

    require(done and marker is not None and request_id is not None,
            "Incomplete first-token stream")
    require(len(token_ids) == limit, f"Expected {limit} output tokens, got {len(token_ids)}")
    require(finish_reasons == ["length"], f"Unexpected finish reasons: {finish_reasons}")
    require(usage is not None and usage.get("completion_tokens") == limit
            and usage.get("prompt_tokens") == marker["prompt_tokens"]
            and usage.get("total_tokens") == marker["prompt_tokens"] + limit,
            f"Usage did not count the P and D tokens exactly once: {usage}")
    return {
        "request_id": request_id,
        "max_tokens": limit,
        "p_token_id": token_ids[0],
        "d_token_ids": token_ids[1:],
        "ttft_ms": round(arrival_ms[0], 3),
        "first_to_second_ms": round(arrival_ms[1] - arrival_ms[0], 3) if limit > 1 else None,
        "finish_reason": finish_reasons[0],
        "usage": usage,
    }


def run_checks(router_url, model, timeout, children=()):
    # A cold Router can return 503 while its bootstrap query is still running.
    deadline = time.monotonic() + min(60, timeout)
    for limit in (1, 2, 16):
        while True:
            check_running(children)
            try:
                result = check_completion(router_url, model, limit, timeout)
                break
            except HTTPError as err:
                if err.code != 503 or limit != 1 or time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        print(json.dumps(result), flush=True)
        yield result


def gpu_mask(value):
    try:
        ids = tuple(int(id_) for id_ in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected four comma-separated GPU IDs") from exc
    if len(ids) != 4 or len(set(ids)) != 4 or min(ids) < 0:
        raise argparse.ArgumentTypeError("Expected four distinct nonnegative GPU IDs")
    return ids


def commands(args):
    pd_scripts = args.pd_scripts.resolve()
    router_script = (args.router_script or pd_scripts / "first_token_router/pd_proxy.py").resolve()
    require(router_script.is_file(), f"Missing external Router script {router_script}")
    serve = pd_scripts / "serve_pd.sh"
    require(serve.is_file(), f"Missing serving script {serve}")
    env = os.environ.copy()
    for name in ("PD_P_PROFILER_DIR", "PD_PID_FILE", "PD_TTFT_PROBE",
                 "VLLM_HCU_MOONCAKE_FIRST_TOKEN"):
        env.pop(name, None)
    plugin_source = ROOT / "adapter_extension/src"
    # The legacy launcher expects a nonempty Adapter path. Reuse the plugin
    # source slot by default so site-packages supplies only the installed Adapter.
    adapter_source = args.adapter_source.resolve() if args.adapter_source else plugin_source
    no_proxy = f"127.0.0.1,localhost,{args.rdma_ip}"
    env.update(
        PD_SOURCE_ROOT=str(pd_scripts.parent),
        PD_PLUGIN_SOURCE=str(plugin_source),
        PD_ADAPTER_SOURCE=str(adapter_source),
        PD_EXPERT_MAP=str(args.expert_map.resolve()),
        PD_RDMA_IP=args.rdma_ip, PD_PEER_IP=args.rdma_ip,
        PD_RDMA_IFACE=args.rdma_iface, PD_NCCL_IFACES=args.rdma_iface,
        PD_RDMA_HCA=args.rdma_hca, PD_NCCL_HCAS=args.rdma_hca,
        PD_P_PORT=str(args.p_port), PD_D_PORT=str(args.d_port),
        PD_BOOTSTRAP_PORT=str(args.bootstrap_port), PD_SERVE_HOST="0.0.0.0",
        PD_P_ASYNC_SCHEDULING="0", PD_SERVED_MODEL_NAME=args.model,
        NO_PROXY=no_proxy, no_proxy=no_proxy,
        PYTHONPATH=os.pathsep.join((str(adapter_source), str(plugin_source))),
    )
    p_url, d_url = (f"http://{args.rdma_ip}:{port}" for port in (args.p_port, args.d_port))
    return {
        "P": (["bash", str(serve), "p"], env | {"PD_GPU_SET": ",".join(map(str, args.p_gpus))}),
        "D": (["bash", str(serve), "d"], env | {"PD_GPU_SET": ",".join(map(str, args.d_gpus))}),
        "Router": ([
            sys.executable, "-u", str(router_script),
            "--prefill", p_url, str(args.bootstrap_port),
            "--decode", d_url, "--host", "127.0.0.1", "--port", str(args.router_port),
        ], env),
    }


def stop(children):
    for _, child, _ in reversed(children):
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    for _, child, _ in reversed(children):
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run_stack(args, services):
    require(sys.platform == "linux", "Start the PD stack inside the eight-card Linux container")
    entry_points = metadata.entry_points(group="hcu_adapter.extensions")
    require(any(ep.name == "das_hcu_mooncake_first_token" for ep in entry_points),
            "Install this checkout's adapter_extension in the serving Python environment first")
    require(args.expert_map.is_file(), f"Missing EP4 expert map: {args.expert_map}")
    for port in (args.p_port, args.d_port, args.bootstrap_port, args.router_port):
        # vLLM can reuse an occupied port. Keep this smoke attached to its own processes.
        with socket.socket() as handle:
            handle.bind(("0.0.0.0", port))

    run_dir = args.output or Path.cwd() / datetime.now().strftime("dsv41_pd_smoke_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Smoke logs: {run_dir.resolve()}", flush=True)
    children = []
    summary = {"status": "failed", "cases": []}
    ready = {
        "P": (f"http://{args.rdma_ip}:{args.p_port}/v1/models",
              f"http://{args.rdma_ip}:{args.bootstrap_port}/hcu/pcp-owners/v3/query"),
        "D": (f"http://{args.rdma_ip}:{args.d_port}/v1/models",),
        "Router": (f"http://127.0.0.1:{args.router_port}/openapi.json",),
    }
    try:
        for name, (command, env) in services.items():
            log_path = run_dir / f"{name.lower()}.log"
            with log_path.open("wb") as log:
                child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((name, child, log_path))
            print(f"Waiting for {name}", flush=True)
            deadline = time.monotonic() + args.startup_timeout
            for url in ready[name]:
                wait_for_url(url, deadline, children)
        summary["cases"].extend(run_checks(
            f"http://127.0.0.1:{args.router_port}", args.model, args.request_timeout, children,
        ))
        summary["status"] = "passed"
    except (Exception, KeyboardInterrupt) as exc:
        summary["error"] = str(exc)
        raise
    finally:
        try:
            stop(children)
        finally:
            (run_dir / "result.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    probe = modes.add_parser("probe", help="Test an already running first-token Router")
    probe.add_argument("--router-url", default="http://127.0.0.1:10470")
    run = modes.add_parser("run", help="Start P, D, and Router in the current container, then test")
    run.add_argument("--plan", action="store_true", help="Print commands without starting a service")
    run.add_argument("--pd-scripts", type=Path, default=DEFAULT_PD_SCRIPTS)
    run.add_argument("--router-script", type=Path, help="Path to the deployed first-token Router")
    run.add_argument("--adapter-source", type=Path)
    run.add_argument("--expert-map", type=Path, default=DEFAULT_MAP)
    run.add_argument("--p-gpus", type=gpu_mask, default="0,1,2,3")
    run.add_argument("--d-gpus", type=gpu_mask, default="4,5,6,7")
    run.add_argument("--rdma-ip", default="12.12.12.30")
    run.add_argument("--rdma-iface", default="ens30f1np1")
    run.add_argument("--rdma-hca", default="mlx5_1")
    run.add_argument("--p-port", type=int, default=16541)
    run.add_argument("--d-port", type=int, default=18020)
    run.add_argument("--bootstrap-port", type=int, default=28998)
    run.add_argument("--router-port", type=int, default=10470)
    run.add_argument("--startup-timeout", type=float, default=3600)
    run.add_argument("--output", type=Path, help="New directory for server logs and JSON results")
    for mode in (run, probe):
        mode.add_argument("--model", default=MODEL)
        mode.add_argument("--request-timeout", type=float, default=120)

    args = parser.parse_args()
    if args.mode == "probe":
        list(run_checks(args.router_url, args.model, args.request_timeout))
        return

    if set(args.p_gpus) & set(args.d_gpus):
        parser.error("The P and D GPU lists must be disjoint")
    ports = (args.p_port, args.d_port, args.bootstrap_port, args.router_port)
    if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
        parser.error("P, D, bootstrap and Router need four distinct valid ports")
    services = commands(args)
    if args.plan:
        for name, (command, env) in services.items():
            print(f"{name}:", flush=True)
            if name == "Router":
                print(shlex.join(command), flush=True)
            else:
                print(f"HIP_VISIBLE_DEVICES={env['PD_GPU_SET']}", flush=True)
                subprocess.run([*command, "--plan"], env=env, check=True)
        return

    run_stack(args, services)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"PD first-token smoke failed: {exc}") from exc
