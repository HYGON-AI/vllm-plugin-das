"""12L full-feature residency-OFF performance run; evidence stays in this worktree."""
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

WORK = Path('/pod/workspace/wt_hisparse_nmz20')
LATEST = WORK / 'nmz20/full12-off-latest.json'
BENCH = Path('/pod/workspace/nw_night/20261124_k31_anomaly/bench')
MODEL = '/model_fast2/Kimi-K3.1-Pro-CHANNEL-INT4-w4a8'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def smi(path):
    result = subprocess.run(['rocm-smi', '--showmeminfo', 'vram', '--showuse'],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    path.write_text(result.stdout)
    return result.stdout


def launch():
    listener = socket.socket()
    listener.bind(('127.0.0.1', 19044))
    listener.close()
    if subprocess.run(['pgrep', '-f', '^VLLM::'], capture_output=True).returncode == 0:
        raise RuntimeError('VLLM workers already exist; clean the owned run before launch')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder = WORK / 'nmz20/results' / ('full12-off-' + stamp)
    folder.mkdir(parents=True)
    smi(folder / 'gpu-before.txt')
    overrides = dict(
        PYTHONPATH=str(WORK),
        LD_LIBRARY_PATH='/usr/local/lib/python3.10/dist-packages/torch/lib:' + os.environ.get('LD_LIBRARY_PATH', ''),
        KIMI3_NUM_LAYERS='12', KIMI3_FOREGROUND='1',
        KIMI3_GPU_MEM_UTIL='0.60', KIMI3_SERVE_PORT='19044',
        VLLM_HCU_HISPARSE_GPU_BLOCKS='4096',
        VLLM_HCU_HISPARSE_MAX_MODEL_LEN='200000',
        VLLM_HCU_HISPARSE_KV_CACHE_BYTES='8589934592',
        VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB='8',
        VLLM_HCU_HISPARSE_RESIDENCY='0', VLLM_HCU_HISPARSE_DEVICE='0',
        VLLM_HCU_HISPARSE_GATHER='0', VLLM_HCU_HISPARSE_EAGER='1',
        KIMI3_KV_TRANSFER=json.dumps(dict(
            kv_connector='MultiConnector', kv_role='kv_both',
            kv_connector_extra_config=dict(connectors=[dict(
                kv_connector='HiSparseConnector', kv_role='kv_both',
                kv_connector_extra_config=dict(host_pool_gib=8))]))))
    removed = [k for k in os.environ if k.startswith(('KIMI3_', 'VLLM_HCU_HISPARSE_', 'DEEPEP_'))
               or k in ('VLLM_HCU_K3_SP_MOE', 'VLLM_SKIP_WEIGHT',
                        'VLLM_KIMI_FLASHKDA_BACKEND', 'VLLM_KIMI_CONV1D_BACKEND')]
    env = {k: v for k, v in os.environ.items() if k not in removed}
    env.update(overrides)
    command = ['setsid', 'bash', '/pod/workspace/kimi31pro/start_dpep_iLB_fork_dp2tp4_hisparse.sh']
    config = dict(folder=str(folder), env=overrides, removed_env=removed,
                  started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  command=command, benchmarks=[])
    save(folder / 'config.json', config)
    (folder / 'command.sh').write_text('env ' + ' '.join(shlex.quote(k+'='+v) for k, v in overrides.items())
                                      + ' ' + shlex.join(command) + '\n')
    with (folder / 'serve.log').open('w') as log:
        process = subprocess.Popen(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
    config['pid'] = process.pid
    save(folder / 'config.json', config)
    save(LATEST, dict(folder=str(folder)))
    print(json.dumps(config, ensure_ascii=False))


def state():
    folder = Path(json.loads(LATEST.read_text())['folder'])
    return folder, json.loads((folder / 'config.json').read_text())


def status():
    folder, config = state()
    lines = (folder / 'serve.log').read_text(errors='replace').splitlines()
    evidence = [line for line in lines if any(s in line for s in (
        'Application startup complete', 'host pool', 'host_pool', 'GPU KV cache',
        'num_gpu_blocks', 'DSPARK=', 'REENTRY:', 'LL_LAYERED', 'OffloadingConnector'))]
    (folder / 'startup-evidence.txt').write_text('\n'.join(evidence) + '\n')
    print(json.dumps(dict(folder=str(folder), pid=config['pid'],
                          ready=any('Application startup complete' in l for l in lines),
                          lines=len(lines), benchmarks=config['benchmarks'])))
    print('\n'.join(lines[-12:]))


def bench():
    folder, config = state()
    if not (folder / 'three-requests-pass.json').exists():
        raise RuntimeError('three consecutive real requests must pass before benchmarks')
    BENCH.mkdir(parents=True, exist_ok=True)
    for label, length in [('4k', 4096), ('32k', 32768), ('128k', 131072)]:
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        name = f'nmz20-off-{label}-real-{stamp}.json'
        command = ['vllm', 'bench', 'serve', '--backend', 'openai',
                   '--base-url', 'http://127.0.0.1:19044', '--endpoint', '/v1/completions',
                   '--model', MODEL, '--trust-remote-code', '--dataset-name', 'random',
                   '--random-input-len', str(length), '--random-output-len', '1024',
                   '--random-range-ratio', '0.0', '--num-prompts', '1',
                   '--max-concurrency', '1', '--ignore-eos', '--seed', '0',
                   '--temperature', '0', '--num-warmups', '0',
                   '--ready-check-timeout-sec', '0', '--save-result', '--save-detailed',
                   '--result-dir', str(BENCH), '--result-filename', name,
                   '--label', f'nmz20-off-{label}-real']
        record = dict(label=label, input_len=length, output_len=1024,
                      result=str(BENCH / name), command=command,
                      started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        config['benchmarks'].append(record)
        save(folder / 'config.json', config)
        save(folder / f'bench-{label}-command.json', command)
        print(f'START {label} {record["result"]}', flush=True)
        start = time.monotonic()
        env = dict(os.environ, PYTHONPATH=str(WORK))
        with (folder / f'bench-{label}.log').open('w') as log:
            result = subprocess.run(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        record.update(exit_code=result.returncode, wall_s=time.monotonic()-start,
                      finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(folder / 'config.json', config)
        print(f'FINISH {label} exit={result.returncode} wall_s={record["wall_s"]:.3f}', flush=True)
        if result.returncode == 0 and Path(record['result']).exists():
            data = json.loads(Path(record['result']).read_text())
            record['metrics'] = {k:data.get(k) for k in (
                'completed', 'failed', 'total_input_tokens', 'total_output_tokens',
                'mean_ttft_ms', 'mean_tpot_ms', 'output_throughput',
                'total_token_throughput', 'duration')}
            save(folder / 'config.json', config)
            for name in ('nmz20_progress.md', 'nmz20_perf.md'):
                with Path('/pod/workspace/kimi31pro/hisparse_handoff', name).open('a') as progress:
                    progress.write('\n- ' + dt.datetime.now(dt.timezone.utc).isoformat()
                        + ' — 12L full-feature residency-OFF bench ' + label + ': '
                        + json.dumps(record['metrics']) + '; raw ' + record['result'] + '\n')
        if result.returncode:
            print((folder / f'bench-{label}.log').read_text(errors='replace')[-6000:], flush=True)
            break


def cleanup():
    folder, config = state()
    pid = config['pid']
    owned = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            p = int(path.name)
            if os.getsid(p) == pid:
                owned.append(p)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    for p in owned:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(8)
    killed = []
    for p in owned:
        try:
            if os.getsid(p) == pid:
                os.kill(p, signal.SIGKILL)
                killed.append(p)
        except ProcessLookupError:
            pass
    time.sleep(3)
    remaining = subprocess.run(['pgrep', '-af', '[V]LLM::'], capture_output=True, text=True).stdout
    save(folder / 'cleanup.json', dict(session=pid, owned_pids=owned,
         sigkill_pids=killed, remaining_vllm=remaining,
         finished_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    print(smi(folder / 'gpu-after.txt'))
    print('Remaining VLLM:', remaining or 'none')


if __name__ == '__main__':
    {'launch': launch, 'status': status, 'bench': bench, 'cleanup': cleanup}[sys.argv[1]]()
