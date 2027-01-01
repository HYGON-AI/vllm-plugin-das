"""Own one Flash service and, for shared CPU Engram, its table owner."""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from guarded_startup_probe import (
    DECODE_OPTIONS, PREFILL_OPTIONS, add_decode_opt, add_prefill_opt,
    decode_cache_key, prefill_cache_key,
)

ROOT = Path(__file__).resolve().parent
REPO = Path('/home/chenhw5/vllmhcu033')


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('role', choices=['p', 'd'])
    parser.add_argument('--replica', type=int, choices=[0, 1], default=0)
    parser.add_argument('--verification', choices=['standard', 'synthetic'], default='standard')
    parser.add_argument('--synthetic-acceptance-rate', type=float, default=0.70,
                        help='Target accepted draft fraction; DFly5 0.70 maps to length 4.5')
    parser.add_argument('--decode-seqs', type=int, default=8)
    parser.add_argument('--decode-active-seqs', type=int, choices=range(1, 9), default=None,
                        help='Maximum concurrently active decode sequences. Use this to tune '
                             'the DFly graph without changing its captured max_num_seqs.')
    parser.add_argument('--decode-capacity', type=int, choices=[64, 128, 384])
    parser.add_argument('--native-ll-optimizations', action='store_true')
    # gfx938 DP8/EP8 D8 A/B selected these values. They are only exported
    # when --native-ll-optimizations is enabled, so the qualified non-native
    # and producer paths keep their existing defaults.
    parser.add_argument('--ll-gemm-hint', type=int, choices=[16, 32, 64, 128], default=16)
    parser.add_argument('--ll-activation-workers', type=int, choices=[16, 32, 64, 128], default=64)
    parser.add_argument('--prefill-budget', type=int, choices=[8192, 16384, 32768, 40960], default=8192)
    parser.add_argument('--prefill-memory', type=float, choices=(.70, .85), default=None)
    parser.add_argument('--profile-dir', type=Path, default=None)
    parser.add_argument('--torch-cpu-threads', type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument('--supernode16', action='store_true')
    add_prefill_opt(parser)
    add_decode_opt(parser)
    parser.add_argument('--engram-ep16', action='store_true',
                        help='Shard Engram across one 16-card instance without a CPU owner')
    parser.add_argument('--eager-dfly-draft', action='store_true')
    parser.add_argument('--model-path')
    parser.add_argument('--node-ip')
    parser.add_argument('--gpu-start', type=int)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--profile', action='store_true',
                        help='Enable on-demand profiling; profiles are separate from benchmarks')
    parser.add_argument('--bf16-prefill', action='store_true')
    opts = parser.parse_args()
    prefill_opts = sorted(set(opts.prefill_opt))
    decode_opts = sorted(set(opts.decode_opt))
    if prefill_opts and (opts.role != 'p' or not opts.supernode16):
        parser.error('--prefill-opt requires the P16 producer with --supernode16')
    if decode_opts and (opts.role != 'd' or not opts.supernode16):
        parser.error('--decode-opt requires the D16 decoder with --supernode16')
    if opts.engram_ep16 and not opts.supernode16:
        parser.error('--engram-ep16 requires --supernode16')
    if opts.prefill_budget==40960 or opts.prefill_memory is not None:
        if opts.role!='p' or not opts.supernode16:
            parser.error("40960 and --prefill-memory require the single PCP16 producer")
    if opts.profile_dir is not None and (not opts.profile_dir.is_absolute() or not opts.profile):
        parser.error('--profile-dir needs --profile and an absolute path')
    tag = opts.role + '16' if opts.supernode16 else f'{opts.role}{opts.replica}'
    if opts.supernode16 and (opts.replica != 0 or opts.gpu_start not in (None, 0)):
        raise ValueError('Supernode16 owns one complete sixteen-card instance')
    run = ROOT / ('cli_checks' if opts.check_only else 'services') / tag
    run.mkdir(parents=True, exist_ok=True)
    model = opts.model_path or ('/home/chenhw5/models/Hy4-flash-Channel-INT4-w4a8' if opts.role == 'p'
                               else '/model_copy/Hy4-flash-Channel-INT4-w4a8')
    os.environ['HY4_FLASH_MODEL_PATH'] = model
    from runtime_spec import prepare
    env, args = prepare(opts.role, synthetic_acceptance_rate=opts.synthetic_acceptance_rate)
    env = dict(os.environ, **env)
    compile_root = ROOT / 'compile_cache'
    if opts.role == 'd' and opts.supernode16 and env.get('HY4_FLASH_D_CACHE_HOME'):
        cache_root = Path(env['HY4_FLASH_D_CACHE_HOME'])
        if cache_root != ROOT.parent / 'cc' or cache_root.resolve()!=cache_root:
            raise ValueError('Unexpected path for the local D16 cache')
        compile_root = cache_root / 'vllm_compile'
        # Keep large new compiler files off the nearly full /home Docker overlay.
        env.update(VLLM_CACHE_ROOT=str(cache_root / 'vllm'),
                   TORCHINDUCTOR_CACHE_DIR=str(cache_root / 'inductor'),
                   TRITON_CACHE_DIR=str(cache_root / 'triton'),
                   TMPDIR=str(cache_root / 'tmp'))
    gpu_start = opts.replica * 8 if opts.gpu_start is None else opts.gpu_start
    if gpu_start not in (0, 8):
        raise ValueError('An eight-card hive must start at GPU 0 or GPU 8')
    env.update(HIP_VISIBLE_DEVICES=','.join(str(x) for x in range(gpu_start, gpu_start + 8)),
               VLLM_HOST_IP=opts.node_ip or ('10.243.1.5' if opts.role == 'p' else '10.243.1.6'),
               DEEP_EP_NORMAL_MNVL='1', ROCSHMEM_GDR_DISABLE_XDP='1', GPU_MAX_HW_QUEUES='4',
               NO_PROXY='*', no_proxy='*', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               # Required by vLLM 0.33 profiling. Without this, accumulated graph
               # dispatches can hide kernels and make gaps look like bubbles.
               HIP_GRAPH_ACCUMULATE_DISPATCH='0')
    # AITER's IPC all-reduce workspace is a separate memory consumer. On the
    # 96 GiB DFly deployment it can make model loading fail before KV sizing.
    # Keep it an explicit experiment instead of silently changing the baseline.
    if os.environ.get('HY4_ENABLE_AITER_AR') == '1':
        env.update(HCU_AITER_AR='1', AITER_AR_MAX_SIZE_MB='8', AITER_AR_SMALL_MESSAGE='off')
    env['OMP_NUM_THREADS'] = str(opts.torch_cpu_threads)
    if opts.supernode16:
        env['HIP_VISIBLE_DEVICES'] = ','.join(map(str, range(16)))
        env['HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16'] = '1'
        # Same per-role settings as the 1215 supernode scripts. Flash's
        # compressed indexer reads the logits limit directly from vLLM.
        env['HCU_VLLM_HY4_HISPARSE'] = '0'
        env['VLLM_DEEPEP_BUFFER_SIZE_MB'] = '1536' if opts.role == 'p' else '4096'
        args['additional_config']['hy4_flash_supernode16'] = True
        if opts.role == 'p':
            env['VLLM_SPARSE_INDEXER_MAX_LOGITS_MB'] = '128'
            args['prefill_context_parallel_size'] = 16
            args['max_num_seqs'] = 1024
            args['async_scheduling'] = False
            env['DG_MEGA_PEER_MEMORY'] = 'ipc'
        else:
            args['data_parallel_size'] = args['data_parallel_size_local'] = 16
        args['gpu_memory_utilization'] = (opts.prefill_memory or .70) if opts.role == 'p' else .90
        args.pop('kv_cache_memory_bytes', None)
    if opts.eager_dfly_draft:
        if opts.role != 'd' or not opts.supernode16:
            raise ValueError('Eager DFly draft trial is restricted to the supernode16 decoder')
        env['HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY_EAGER_DRAFT'] = '1'
        args['additional_config']['hy4_flash_eager_dfly_draft'] = True
        args['speculative_config']['enforce_eager'] = True
    base = (29420 if opts.role == 'p' else 29430) + opts.replica * 2
    env['VLLM_MOONCAKE_BOOTSTRAP_PORT'] = str(base + 1)
    env['VLLM_PORT'] = str(29540 + (0 if opts.role == 'p' else 20) + opts.replica * 10)
    if opts.bf16_prefill:
        if opts.role != 'p':
            raise ValueError('--bf16-prefill is a producer-only diagnostic setting')
        env['HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL'] = '1'
    if opts.native_ll_optimizations:
        if opts.role != 'd':
            raise ValueError('--native-ll-optimizations is a decoder-only setting')
        env['HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS'] = '1'
        env['HCU_HY4_FLASH_LL_ACTIVATION_WORKERS'] = str(opts.ll_activation_workers)
        env['HCU_HY4_FLASH_LL_GEMM_HINT'] = str(opts.ll_gemm_hint)
    if opts.role == 'p':
        args['max_num_batched_tokens'] = args['max_num_scheduled_tokens'] = opts.prefill_budget
        if opts.prefill_budget > 8192:
            env['HCU_HY4_FLASH_EXPERIMENTAL_PCP_LARGE_BUDGET'] = '1'
            args['additional_config']['hy4_flash_pcp_large_budget'] = True
    if opts.profile:
        args['profiler_config'] = {
            'profiler': 'torch', 'torch_profiler_dir': str(opts.profile_dir or ROOT / 'profiles' / tag),
            'torch_profiler_with_stack': False, 'torch_profiler_record_shapes': False,
            'ignore_frontend': True, 'max_iterations': 5,
        }
    args.update(model=model, tokenizer='/model_copy/chenhw5_hy4_night_20261216/ref_tokenizer', master_port=int(env['VLLM_PORT']),
                data_parallel_rpc_port=29700 + opts.replica * 10,
                data_parallel_address='127.0.0.1')
    if opts.role == 'd':
        args['max_num_seqs'] = opts.decode_seqs
        if opts.decode_active_seqs is not None:
            if opts.decode_active_seqs > opts.decode_seqs:
                parser.error('--decode-active-seqs cannot exceed --decode-seqs')
            args['max_num_active_seqs'] = opts.decode_active_seqs
        if opts.decode_seqs > 8:
            args['max_num_batched_tokens'] = args['max_num_scheduled_tokens'] = 72
            args['additional_config']['hy4_flash_ll_capacity'] = 384
            args['compilation_config']['cudagraph_capture_sizes'] = [1, 2, 4, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72]
        if opts.decode_capacity is not None:
            args['additional_config']['hy4_flash_ll_capacity'] = opts.decode_capacity
        if opts.native_ll_optimizations:
            args['compilation_config']['cudagraph_capture_sizes'] = [
                size for size in [1, 2, 4, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66]
                if size <= 6 * opts.decode_seqs]
            # Do not reuse pre-review compiled graphs after changing the
            # native router's padding contract.
            args['compilation_config']['cache_dir'] = str(
                compile_root / ('eager_dfly_draft_v1' if opts.eager_dfly_draft
                                         else 'reviewed_native_padding_v1') / tag)
        args['speculative_config']['rejection_sample_method'] = opts.verification
        if opts.verification == 'standard':
            args['speculative_config'].pop('synthetic_acceptance_length', None)
    if opts.role=='d':
        budget=int(os.environ.get('HY4_D_BUDGET','128'))
        if budget not in (72,128) or args['additional_config']['hy4_flash_ll_capacity']!=128:
            raise ValueError('Requires 128-slot LL transport')
        args['max_num_scheduled_tokens']=args['max_num_batched_tokens']=budget
        if os.environ.get('HY4_D_ROUTE','1')=='1':
            env['PATH'] = str(Path(__file__).parent/'bin')+':'+env['PATH']
    # Roles in separate processes need distinct HF config directories.
    hf_dir = run / 'hf_config'
    hf_dir.mkdir(exist_ok=True)
    source = Path(args['hf_config_path']) / 'config.json'
    (hf_dir / 'config.json').write_bytes(source.read_bytes())
    args['hf_config_path'] = str(hf_dir)
    engram_mode = 'ep16' if opts.engram_ep16 else 'shared'
    owner_socket = None
    if prefill_opts or decode_opts:
        selected = prefill_opts or decode_opts
        mapping = PREFILL_OPTIONS if prefill_opts else DECODE_OPTIONS
        cache_key = prefill_cache_key if prefill_opts else decode_cache_key
        args['additional_config'].update({mapping[opt]: True for opt in selected})
        compilation = args['compilation_config']
        cache = compilation.get('cache_dir') or ROOT / 'compile_cache' / tag
        compilation['cache_dir'] = str(Path(cache) / cache_key(selected))
    if opts.engram_ep16:
        extra = args['additional_config']
        extra.pop('hyv4_flash_engram_shared', None)
        extra.update(hyv4_flash_engram_ep16=True, hyv4_flash_engram_cpu_offload=False)
        # Keep the existing decoder cache variants separate from each other.
        compile_config = args['compilation_config']
        cache = compile_config.get('cache_dir') or ROOT / 'compile_cache' / tag
        compile_config['cache_dir'] = str(Path(cache) / 'engram_ep16_v1')
    else:
        env.setdefault('HCU_HY4_ENGRAM_TIMING_DIR', str(run / 'engram_timing'))
        owner_socket = Path(tempfile.mkdtemp(prefix=f'cf-{tag}-')) / 'owner.sock'
        run_id = secrets.token_hex(16)
        args['additional_config']['hyv4_flash_engram_shared'] = {
            'socket': str(owner_socket), 'run_id': run_id}
    if 'indexpool' in prefill_opts:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from experiments.hy4_flash_share_20261212.prepare_dynamic_indexpool import activate
        activate(env, run)
    argv = ['vllm', 'serve', args.pop('model'), '--host', '0.0.0.0', '--port', str(base),
            '--api-server-count', '1']
    for name, value in args.items():
        flag = '--' + name.replace('_', '-')
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            else:
                argv.append('--no-' + name.replace('_', '-'))
        elif isinstance(value, dict):
            argv.extend([flag, json.dumps(value, separators=(',', ':'))])
        elif isinstance(value, list):
            argv.extend([flag, *map(str, value)])
        elif value is not None:
            argv.extend([flag, str(value)])
    from cold import evidence
    evidence(opts.role,env,args,ROOT if opts.role=='p' else ROOT.parent)
    if opts.check_only:
        os.environ.update(env)
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        from vllm.entrypoints.cli.serve import cmd_init
        from vllm.engine.arg_utils import EngineArgs
        from vllm.config import set_current_vllm_config
        from hcu_vllm_das.models.hy_v4_flash.model import validate_runtime
        cli = FlexibleArgumentParser()
        subparsers = cli.add_subparsers(dest='subparser')
        for command in cmd_init():
            command.subparser_init(subparsers)
        parsed = cli.parse_args(argv[1:])
        parsed.model = parsed.model_tag or parsed.model
        config = EngineArgs.from_cli_args(parsed).create_engine_config()
        with set_current_vllm_config(config):
            validate_runtime(config)
        if any(config.additional_config.get(PREFILL_OPTIONS[opt]) is not True for opt in prefill_opts):
            raise RuntimeError('EngineConfig dropped requested prefill options')
        if any(config.additional_config.get(DECODE_OPTIONS[opt]) is not True for opt in decode_opts):
            raise RuntimeError('EngineConfig dropped requested decode options')
        (run / 'checked_argv.json').write_text(json.dumps(argv, indent=2) + '\n')
        (run / 'checked_config_summary.json').write_text(json.dumps({
            'engram_mode': engram_mode,
            'prefill_opts': prefill_opts,
            'decode_opts': decode_opts,
            'max_num_batched_tokens': config.scheduler_config.max_num_batched_tokens,
            'max_num_scheduled_tokens': config.scheduler_config.max_num_scheduled_tokens,
            'gpu_memory_utilization': config.cache_config.gpu_memory_utilization,
            'async_scheduling': config.scheduler_config.async_scheduling,
            'target_enforce_eager': config.model_config.enforce_eager,
            'draft_enforce_eager': (config.speculative_config.enforce_eager
                                    if config.speculative_config else None),
            'data_parallel_size': config.parallel_config.data_parallel_size,
            'prefill_context_parallel_size': config.parallel_config.prefill_context_parallel_size,
        }, indent=2) + '\n')
        print('ROLE_CLI_AND_ENGINE_CONFIG_OK', tag, opts.verification, opts.decode_seqs, flush=True)
        return
    state = {'wrapper_pid': os.getpid(), 'role': opts.role, 'replica': opts.replica,
             'verification': opts.verification, 'http_port': base,
             'decode_active_seqs': opts.decode_active_seqs,
             'synthetic_acceptance_rate_target': (opts.synthetic_acceptance_rate
                 if opts.role == 'd' and opts.verification == 'synthetic' else None),
             'bootstrap_port': base + 1, 'engram_mode': engram_mode, 'argv': argv,
             'phase': 'loading_engram' if owner_socket is not None else 'service_starting',
             'gpus': env['HIP_VISIBLE_DEVICES'],
             'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    if prefill_opts:
        state['prefill_opts'] = prefill_opts
    if decode_opts:
        state['decode_opts'] = decode_opts
    if owner_socket is not None:
        state['owner_socket'] = str(owner_socket)
    state['environment'] = {key: env[key] for key in (
        'HCU_HY4_ENGRAM_TIMING_DIR', 'HY4_FLASH_D_CACHE_HOME', 'TRITON_CACHE_DIR',
        'VLLM_CACHE_ROOT', 'TORCHINDUCTOR_CACHE_DIR', 'TMPDIR',
        'HCU_VLLM_HY4_HISPARSE', 'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB',
        'VLLM_DEEPEP_BUFFER_SIZE_MB',
        'HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL', 'HIP_VISIBLE_DEVICES',
        'HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS', 'HCU_HY4_FLASH_LL_ACTIVATION_WORKERS',
        'HCU_HY4_FLASH_EXPERIMENTAL_PCP_LARGE_BUDGET',
        'HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16',
        'HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY_EAGER_DRAFT',
        'HCU_HY4_FLASH_LL_GEMM_HINT',
        'OMP_NUM_THREADS',
        'VLLM_USE_V2_MODEL_RUNNER', 'HCU_ADAPTER_HOST', 'VLLM_PLUGINS',
        'W4A8_HANG_FIX', 'W4A8_BM', 'DG_MEGA_PEER_MEMORY', 'VLLM_HOST_IP',
        'VLLM_MOONCAKE_BOOTSTRAP_PORT') if key in env}

    def publish(**updates):
        state.update(updates)
        temp = run / 'state.json.tmp'
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(run / 'state.json')

    children = []
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        owner = None
        if owner_socket is not None:
            owner_env = dict(env, HCU_ADAPTER_HOST='none', VLLM_PLUGINS='none')
            with (run / 'owner.log').open('ab', buffering=0) as owner_log:
                owner = subprocess.Popen([sys.executable, '-u', '-m',
                    'hcu_vllm_das.models.hy_v4_flash.shared_engram', '--model', model,
                    '--socket', str(owner_socket), '--run-id', run_id], env=owner_env,
                    stdout=owner_log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(owner)
            publish(owner_pid=owner.pid)
            deadline = time.monotonic() + 2400
            while not owner_socket.exists():
                if owner.poll() is not None:
                    raise RuntimeError(f'Engram owner exited {owner.returncode}')
                if time.monotonic() > deadline:
                    raise TimeoutError('Shared Engram owner startup exceeded 40 minutes')
                time.sleep(2)
        with (run / 'server.log').open('ab', buffering=0) as service_log:
            service = subprocess.Popen(argv, env=env, stdout=service_log,
                                       stderr=subprocess.STDOUT, start_new_session=True, cwd=REPO)
        children.append(service)
        publish(phase='service_starting', service_pid=service.pid)
        while service.poll() is None:
            if owner is not None and owner.poll() is not None:
                raise RuntimeError('Shared Engram owner exited while service was running')
            time.sleep(2)
        raise RuntimeError(f'vLLM service exited {service.returncode}')
    except KeyboardInterrupt:
        publish(phase='stopped')
    except Exception as exc:
        publish(phase='failed', error=str(exc))
        raise
    finally:
        for child in reversed(children):
            if child.poll() is None:
                # Let vLLM coordinate its own workers before touching the owner.
                # Sending SIGTERM to every worker at once can interrupt native
                # collective teardown while peers still own shared buffers.
                child.terminate()
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        tag = f'{sys.argv[1]}0' if len(sys.argv) > 1 and sys.argv[1] in ('p', 'd') else 'unknown'
        if '--replica' in sys.argv:
            tag = tag[0] + sys.argv[sys.argv.index('--replica') + 1]
        if '--supernode16' in sys.argv:
            tag = tag[0] + '16'
        folder = ROOT / ('cli_checks' if '--check-only' in sys.argv else 'services') / tag
        folder.mkdir(parents=True, exist_ok=True)
        state_path = folder / 'state.json'
        old = json.loads(state_path.read_text()) if state_path.exists() else {}
        if old.get('wrapper_pid') != os.getpid():
            old = {'wrapper_pid': os.getpid()}
        old.update(phase='failed', error=str(error), traceback=traceback.format_exc())
        state_path.write_text(json.dumps(old, indent=2) + '\n')
        (folder / 'wrapper_error.log').write_text(traceback.format_exc())
        raise
