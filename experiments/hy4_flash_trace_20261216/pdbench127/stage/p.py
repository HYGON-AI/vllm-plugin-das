#!/usr/bin/env python3
"""Run only the verified HY4-Flash PCP16 P role in the existing pod2c2 container.

This is a foreground wrapper. The caller checks reservation, GPUs and ownership
before starting, and sends SIGTERM to the validated wrapper_pid on shutdown.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
ROOT = Path('/model_copy/chenhw5_hy4_night_20261216')
MODEL = Path('/model_copy/Hy4-flash-Channel-INT4-w4a8')
PROJECT = Path('/home/chenhw5/hy4_project/hy4_flash_pd_20261213')
REPO = Path('/home/chenhw5/vllmhcu033')
REF_FILE = PROJECT / 'review_20261216/role_bench/long_context/reference.json'
REF_SHA = '70c96cf5361f726db8c22149c434b9dc588fff242678e791aeb6c25a79b1f5a1'
MODEL_SHA = '1799c0d7856749442af751f6c8a2b1836af0c3f1b9ca7d1c4fa6f85ec93aa3ca'
IP = '10.243.1.6'
MAXLEN = 327680
CACHE = None
FLAGS = dict(HCU_HY4_FLASH_FAST_TEXT_MROPE='1', HCU_HY4_FLASH_TUNE_IHC_PRE='1',
             HCU_HY4_FLASH_P_H32='1', VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL='1')


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def local_dir(raw):
    name = socket.gethostname().split('.')[0]
    require(name == 'pod2c2', f'P127 requires pod2c2, got {name}')
    require(any(line.strip() == '|-- '+IP for line in Path('/proc/net/fib_trie').read_text().splitlines()),
            'missing local /32 address '+IP)
    require(Path('/model_copy').is_mount(), '/model_copy is not mounted')
    path = Path(raw)
    require(path.is_absolute() and path == path.resolve() and path.is_relative_to(ROOT),
            'use a non-symlink absolute path under '+str(ROOT))
    return path


def checked_reference():
    def verify(path, digest):
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                'file missing or changed: '+str(path))
    verify(REF_FILE, REF_SHA)
    cfg = json.loads(REF_FILE.read_text())
    for name, digest in cfg['source_sha256'].items():
        verify(PROJECT / name, digest)
    verify(MODEL / 'config.json', MODEL_SHA)
    ix = json.loads((MODEL / 'model.safetensors.index.json').read_text())
    shards = set(ix['weight_map'].values())
    require(shards and all((MODEL/n).is_file() and (MODEL/n).stat().st_size > 0 for n in shards),
            'model shard set incomplete')
    return cfg['roles']['p']


def expected_argv(ref, run, check):
    argv = ref['argv'].copy()
    argv[2] = str(MODEL)
    folder = run / ('cli_checks' if check else 'services') / 'p16'
    for flag, value in [('--tokenizer', ROOT/'ref_tokenizer'), ('--max-model-len', MAXLEN),
                        ('--hf-config-path', folder / 'hf_config')]:
        argv[argv.index(flag)+1] = str(value)
    for flag, key, value in [
        ('--profiler-config', 'torch_profiler_dir', run / 'profiles/p16'),
        ('--compilation-config', 'cache_dir', CACHE/'vllm_compile/p16')]:
        i = argv.index(flag)+1
        data = json.loads(argv[i])
        if key == 'cache_dir':
            value = value / Path(data[key]).relative_to(PROJECT/'compile_cache/p16')
        data[key] = str(value)
        argv[i] = json.dumps(data, separators=(',', ':'))
    return argv


def ensure_ports():
    wanted = {29420,29421,29540,29700}
    for name in ('tcp', 'tcp6'):
        f = Path('/proc/net') / name
        if f.exists():
            for line in f.read_text().splitlines()[1:]:
                row = line.split()
                port = int(row[1].split(':')[1], 16)
                if row[3] == '0A' and port in wanted:
                    raise RuntimeError(f'local port {port} in use, abort P start')


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2)+'\n')
    tmp.replace(path)


def run_p(run, check):
    global CACHE
    from cold import allocate
    CACHE=allocate('p',run)
    require(Path('/.dockerenv').exists() and shutil.which('vllm'), 'use the existing 127 Flash container')
    ref = checked_reference()
    required = expected_argv(ref, run, check)
    folder = run / ('cli_checks' if check else 'services') / 'p16'
    if not check:
        ensure_ports()
        require(not folder.exists(), 'use a new P run directory, existing services/p16 found')
    run.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=check)
    if not check:
        require(not os.path.lexists(run/'state.json'), 'existing state.json must not be replaced')
        (run/'state.json').symlink_to('services/p16/state.json')
    (run/'profiles/p16').mkdir(parents=True, exist_ok=True)
    require(CACHE.resolve() == CACHE, 'unexpected link for P compilation cache')
    cache_vars = {'VLLM_CACHE_ROOT':'vllm', 'TORCHINDUCTOR_CACHE_DIR':'inductor',
                  'TRITON_CACHE_DIR':'triton', 'TMPDIR':'tmp', 'XDG_CACHE_HOME':'xdg',
                  'TORCH_EXTENSIONS_DIR':'torch_extensions'}
    for key, sub in cache_vars.items():
        path = CACHE / sub
        require(path.resolve() == path, 'unexpected cache symlink')
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    for name in ('HY4_FLASH_D_CACHE_HOME', 'HCU_HY4_FLASH_D_H32', 'HCU_HY4_FLASH_D_SWA_K512',
                 'HCU_HY4_FLASH_D_FUSED_SWA', 'HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY_EAGER_DRAFT',
                 'HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL', 'HCU_HY4_FLASH_P_MQA'):
        os.environ.pop(name, None)
    for key in list(os.environ):
        if key.lower() in {'http_proxy','https_proxy','all_proxy'}:
            os.environ.pop(key)
    os.environ.update(FLAGS, HY4_FLASH_MODEL_PATH=str(MODEL), VLLM_HOST_IP=IP, NO_PROXY='*',
                      no_proxy='*', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0, str(PROJECT))
    import guarded_startup_probe as probe
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import serve_role
    import runtime_spec
    runtime_spec.ROOT = serve_role.ROOT = run
    runtime_spec.MODEL = str(MODEL)
    orig = runtime_spec.prepare

    def prepare(role, **kwargs):
        require(role == 'p', 'single P only')
        env, args = orig(role, **kwargs)
        args['max_model_len'] = MAXLEN
        args['compilation_config']['cache_dir'] = str(CACHE/'vllm_compile/p16')
        return env, args

    runtime_spec.prepare = prepare
    args = ['serve_role.py','p','--supernode16','--torch-cpu-threads','1',
            '--model-path',str(MODEL),'--node-ip',IP,'--prefill-budget','40960',
            '--prefill-memory','0.85', *probe.prefill_cli(ref['prefill_opts']),
            '--profile', '--profile-dir',str(run/'profiles/p16'),'--engram-ep16',
            '--verification',ref['verification']]
    if check:
        args.append('--check-only')
    sys.argv = args
    save(folder/'wrapper_argv.json', args)
    compare_env = dict(ref['environment'], **FLAGS, VLLM_HOST_IP=IP)
    expected = dict(wrapper_pid=os.getpid(), wrapper_file=str(Path(__file__).resolve()),
                    command=required, environment=compare_env, role='p',
                    http_port=29420, node=socket.gethostname(), check_only=check)
    save(folder/'expected.json', expected)

    # Restrict only this process' wrapper entry point. The original serve_role
    # coordinates graceful termination, state.json and dedicated server.log.
    class CheckedSubprocess:
        STDOUT = subprocess.STDOUT
        TimeoutExpired = subprocess.TimeoutExpired

        @staticmethod
        def Popen(argv, **kwargs):
            require(not check and argv == required, 'unverified P service command')
            child_env = kwargs['env']
            for name, value in compare_env.items():
                require(child_env.get(name)==value, 'unexpected P child setting '+name)
            require(kwargs['cwd']==REPO and kwargs.get('start_new_session') is True,
                    'unexpected server process settings')
            ensure_ports()
            return subprocess.Popen(argv, **kwargs)

    serve_role.subprocess = CheckedSubprocess
    if check:
        import torch

        def no_cuda(*args, **kwargs):
            raise RuntimeError('unexpected CUDA initialization during P check')

        torch.cuda._lazy_init = no_cuda
    serve_role.main()
    if check:
        require(not torch.cuda.is_initialized(), 'P check initialized CUDA')
        require(json.loads((folder/'checked_argv.json').read_text())==required,
                'P candidate CLI differs from opt03tail')
        summary = json.loads((folder/'checked_config_summary.json').read_text())
        require(summary['prefill_context_parallel_size']==16 and summary['data_parallel_size']==1
                and summary['engram_mode']=='ep16' and summary['prefill_opts']==ref['prefill_opts']
                and summary['max_num_batched_tokens']==40960, 'unexpected PCP/DP/EP shape')
        print('P127_CHECK_OK', folder, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--check-only', action='store_true')
    opt = ap.parse_args()
    run = local_dir(opt.run_dir)
    try:
        run_p(run, opt.check_only)
    except Exception:
        if run.is_dir():
            save(run/f'p_launch_error_{os.getpid()}.json',{'error':traceback.format_exc()})
        raise


if __name__=='__main__':
    main()
