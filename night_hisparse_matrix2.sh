#!/usr/bin/env bash
# Future GPU session runner. --dry-run uses only the Python standard library.
set -euo pipefail
exec python3 - "$@" <<'PY'
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def positive_csv(value):
    values = [int(v) for v in value.split(',')]
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError('expected comma-separated positive integers')
    return values


def parse():
    p = argparse.ArgumentParser(description='Later GPU validation: real greedy equality or DecodeBench TPOT matrix.')
    p.add_argument('--model', required=True)
    p.add_argument('--gpu-kib', type=positive_csv, default=[4194304, 8388608, 12582912])
    p.add_argument('--host-gib', type=positive_csv, default=[12, 8, 4])
    p.add_argument('--phase', choices=['matrix', 'greedy'], default='matrix')
    p.add_argument('--modes', default='off,on')
    p.add_argument('--prompts-file', type=Path, help='greedy: JSON array of prompt token-ID arrays')
    p.add_argument('--input-len', type=int, default=131072)
    p.add_argument('--output-len', type=int, default=1024)
    p.add_argument('--num-prompts', type=int, default=16)
    p.add_argument('--concurrency', type=int, default=1)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--tp', type=int, default=1)
    p.add_argument('--port', type=int, default=18080)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--vllm-bin', default='vllm')
    p.add_argument('--server-arg', action='append', default=[], help='repeat; use --server-arg=--enforce-eager')
    p.add_argument('--bench-arg', action='append', default=[], help='repeat extra installed benchmark CLI arguments')
    p.add_argument('--startup-timeout', type=float, default=1200)
    p.add_argument('--bench-timeout', type=float, default=7200)
    p.add_argument('--max-tpot-ratio', type=float, default=1.10)
    p.add_argument('--output-dir', type=Path, default=Path('artifacts') / dt.datetime.now(dt.timezone.utc).strftime('hisparse-%Y%m%dT%H%M%SZ'))
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    a.modes = a.modes.split(',')
    if a.modes != ['off', 'on']:
        p.error('--modes must be off,on so every candidate has a paired baseline')
    if any(v <= 0 for v in (a.input_len, a.output_len, a.num_prompts, a.concurrency, a.repeats, a.tp,
                            a.startup_timeout, a.bench_timeout, a.max_tpot_ratio)):
        p.error('lengths, counts, timeouts and thresholds must be positive')
    if not 1 <= a.port <= 65535:
        p.error('port must be in 1..65535')
    if a.phase == 'greedy' and not a.prompts_file and not a.dry_run:
        p.error('--prompts-file is required for real-prefill greedy validation')
    return a


def http_json(url, payload=None, timeout=30):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def stop(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


def wait_ready(process, a):
    deadline = time.monotonic() + a.startup_timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'server exited with status {process.returncode}; inspect server.log')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError('server readiness timeout')


def greedy(a, case_dir):
    prompts = json.loads(a.prompts_file.read_text())
    if not isinstance(prompts, list) or not prompts:
        raise ValueError('prompts file must contain a nonempty array')
    outputs = []
    for i, prompt in enumerate(prompts):
        if (not isinstance(prompt, list) or len(prompt) != a.input_len
                or any(type(t) is not int or t < 0 for t in prompt)):
            raise ValueError('each prompt must contain exactly --input-len non-negative token IDs')
        response = http_json(f'http://127.0.0.1:{a.port}/v1/completions', dict(
            model='hisparse-validation', prompt=prompt, max_tokens=a.output_len,
            temperature=0, top_p=1, seed=a.seed, ignore_eos=True,
            return_token_ids=True, stream=False), timeout=a.bench_timeout)
        (case_dir / f'response-{i}.json').write_text(json.dumps(response, indent=2))
        tokens = response['choices'][0].get('token_ids')
        if not isinstance(tokens, list) or len(tokens) != a.output_len:
            raise RuntimeError('missing/full-length token_ids; text equality is insufficient')
        if response['usage']['prompt_tokens'] != a.input_len:
            raise RuntimeError('server prompt length differs from requested length')
        outputs.append(dict(prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(), token_ids=tokens))
    (case_dir / 'tokens.json').write_text(json.dumps(outputs, indent=2))
    return dict(completed=len(outputs))


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    a = parse()
    root = Path.cwd().resolve()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = 'unknown'
    (out / 'manifest.json').write_text(json.dumps(dict(
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        commit=commit, python=sys.version, platform=platform.platform(), cwd=str(root)), indent=2))
    fields = ['phase', 'gpu_kib', 'gpu_bytes', 'host_gib', 'mode', 'repeat', 'status', 'completed',
              'mean_tpot_ms', 'median_tpot_ms', 'p99_tpot_ms', 'mean_ttft_ms',
              'output_throughput', 'tpot_ratio', 'exact_tokens', 'artifact_dir', 'error']
    baselines = {}
    failures = 0
    with (out / 'matrix.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for gpu_kib, host_gib, repeat, mode in itertools.product(a.gpu_kib, a.host_gib, range(a.repeats), a.modes):
            case_dir = out / f'{a.phase}-gpu{gpu_kib}-host{host_gib}-r{repeat}-{mode}'
            case_dir.mkdir()
            row = dict(phase=a.phase, gpu_kib=gpu_kib, gpu_bytes=gpu_kib * 1024,
                       host_gib=host_gib, mode=mode, repeat=repeat, artifact_dir=str(case_dir), status='error')
            extra = {'host_pool_gib': host_gib}
            child = dict(kv_connector='HiSparseConnector', kv_role='kv_both', kv_connector_extra_config=extra)
            transfer = child if a.phase == 'greedy' else dict(
                kv_connector='MultiConnector', kv_role='kv_both', kv_connector_extra_config=dict(connectors=[
                    dict(kv_connector='DecodeBenchConnector', kv_role='kv_both',
                         kv_connector_extra_config=dict(fill_mean=0.015, fill_std=0.0)), child]))
            env_flags = dict(VLLM_HCU_HISPARSE='1', VLLM_HCU_HISPARSE_RESIDENCY=str(int(mode == 'on')),
                             VLLM_HCU_HISPARSE_GATHER='0', VLLM_HCU_HISPARSE_KV_CACHE_BYTES=str(gpu_kib * 1024),
                             VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB='0', VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK='0',
                             VLLM_PLUGINS='hcu,hcu_model,hcu_ops',
                             VLLM_LOGGING_LEVEL=os.environ.get('VLLM_LOGGING_LEVEL', 'INFO'), PYTHONPATH=str(root) + os.pathsep + os.environ.get('PYTHONPATH', ''))
            server = [a.vllm_bin, 'serve', a.model, '--served-model-name', 'hisparse-validation', '--host', '127.0.0.1',
                      '--port', str(a.port), '--tensor-parallel-size', str(a.tp), '--seed', str(a.seed),
                      '--max-model-len', str(a.input_len + a.output_len + 64),
                      '--kv-transfer-config', json.dumps(transfer), *a.server_arg]
            bench = [a.vllm_bin, 'bench', 'serve', '--backend', 'vllm', '--base-url', f'http://127.0.0.1:{a.port}',
                     '--endpoint', '/v1/completions', '--model', 'hisparse-validation', '--tokenizer', a.model,
                     '--dataset-name', 'random', '--random-input-len', str(a.input_len),
                     '--random-output-len', str(a.output_len), '--random-range-ratio', '0.0', '--temperature', '0',
                     '--num-prompts', str(a.num_prompts), '--max-concurrency', str(a.concurrency),
                     '--seed', str(a.seed), '--ignore-eos', '--save-result', '--save-detailed',
                     '--result-dir', str(case_dir), '--result-filename', 'benchmark.json', *a.bench_arg]
            (case_dir / 'commands.json').write_text(json.dumps(dict(env=env_flags, server=server,
                                                                  benchmark=bench if a.phase == 'matrix' else None), indent=2))
            process = None
            try:
                if a.dry_run:
                    row['status'] = 'dry_run'
                    print(json.dumps(dict(case=str(case_dir), flags=env_flags, server=server, benchmark=bench)))
                else:
                    with socket.socket() as probe:
                        if probe.connect_ex(('127.0.0.1', a.port)) == 0:
                            raise RuntimeError('port already in use; refusing to touch an existing service')
                    env = os.environ.copy()
                    # Remove inherited competing overrides; each case records its complete controls.
                    for key in ('VLLM_HCU_HISPARSE_GPU_BLOCKS', 'VLLM_HCU_HISPARSE_MAX_MODEL_LEN'):
                        env.pop(key, None)
                    env.update(env_flags)
                    with (case_dir / 'server.log').open('w') as server_log:
                        process = subprocess.Popen(server, env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
                        wait_ready(process, a)
                        if a.phase == 'matrix':
                            with (case_dir / 'benchmark.log').open('w') as log:
                                subprocess.run(bench, env=env, stdout=log, stderr=subprocess.STDOUT,
                                               check=True, timeout=a.bench_timeout)
                            result = json.loads((case_dir / 'benchmark.json').read_text())
                            for key in ('completed', 'mean_tpot_ms', 'median_tpot_ms', 'p99_tpot_ms', 'mean_ttft_ms', 'output_throughput'):
                                row[key] = result.get(key, '')
                            if result.get('completed') != a.num_prompts:
                                raise RuntimeError('benchmark did not complete every request')
                            if result.get('total_input_tokens') != a.num_prompts * a.input_len or result.get('total_output_tokens') != a.num_prompts * a.output_len:
                                raise RuntimeError('benchmark did not use the exact requested token lengths')
                            if not float(row.get('median_tpot_ms') or 0) > 0:
                                raise RuntimeError('missing/invalid TPOT measurement')
                        else:
                            row.update(greedy(a, case_dir))
                        row['status'] = 'ok'
                        key = (gpu_kib, host_gib, repeat)
                        if mode == 'off':
                            baselines[key] = dict(row)
                        elif key not in baselines:
                            raise RuntimeError('paired baseline failed; candidate cannot pass acceptance')
                        elif a.phase == 'matrix':
                            row['tpot_ratio'] = float(row['median_tpot_ms']) / float(baselines[key]['median_tpot_ms'])
                            if row['tpot_ratio'] > a.max_tpot_ratio:
                                raise RuntimeError('candidate exceeds paired TPOT ratio threshold')
                        else:
                            baseline_tokens = json.loads((Path(baselines[key]['artifact_dir']) / 'tokens.json').read_text())
                            row['exact_tokens'] = json.loads((case_dir / 'tokens.json').read_text()) == baseline_tokens
                            if not row['exact_tokens']:
                                raise RuntimeError('greedy token IDs differ from baseline')
            except Exception as exc:
                row['status'] = 'error'
                row['error'] = str(exc)
                failures += 1
            finally:
                stop(process)
                writer.writerow(row)
                stream.flush()
    print(out / 'matrix.csv')
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
PY
