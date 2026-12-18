"""One independent TP-only W4A8 worker. In-container entry pointed at the same vLLM install."""
from pathlib import Path
import hashlib,json,os,signal,sys,subprocess,time,re,socket
BASE=Path('/model_copy/chenhw5_hy4_night_20261216')
MODEL='/model_copy/Hy4-flash-Channel-INT4-w4a8'
def make(root,t,start,q):
    assert t in (2,4,8,16) and start%t==0 and 0<=start<=16-t and q in (4096,5120,8192,10240,16384,20480,24576,40960)
    port=31000+start
    flags={'HCU_ADAPTER_HOST':'vllm','VLLM_PLUGINS':'hcu_adapter','VLLM_USE_V2_MODEL_RUNNER':'1',
        # Recognize the exact reviewed Core033 ABI backport. pcp_runtime.requested
        # additionally requires hy4_flash_pcp=True, absent in this TP-only run.
        'HCU_HY4_FLASH_EXPERIMENTAL_PCP':'1',
        'HIP_VISIBLE_DEVICES':','.join(map(str,range(start,start+t))),'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB':'128',
        'HCU_VLLM_HY4_HISPARSE':'0','HCU_HY4_FLASH_FAST_TEXT_MROPE':'1','HCU_HY4_FLASH_TUNE_IHC_PRE':'1',
        'VLLM_HOST_IP':'127.0.0.1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
        'TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','VLLM_NO_USAGE_STATS':'1','OMP_NUM_THREADS':'1',
        'NO_PROXY':'*','no_proxy':'*','HY4_PARALLEL_PROMPT':'1',
        'PYTHONPATH':str(BASE/('tpcheck18/atp2/src' if t==2 else 'variants/attn_f610f2e2/adapter_extension/src'))+':/usr/local/lib/python3.12/site-packages:/usr/local/:'}
    for k,sub in [('VLLM_CACHE_ROOT','vllm'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),
                  ('XDG_CACHE_HOME','xdg'),('TORCH_EXTENSIONS_DIR','extensions'),('TMPDIR','tmp')]:
        flags[k]=str(root/'cc'/sub)
    args=['vllm','serve',MODEL,'--host','127.0.0.1','--port',str(port),'--api-server-count','1',
          '--tensor-parallel-size',str(t),'--pipeline-parallel-size','1','--prefill-context-parallel-size','1',
          '--data-parallel-size','1','--data-parallel-size-local','1','--moe-backend','aiter','--enforce-eager',
          '--max-num-seqs','16','--max-num-batched-tokens',str(q),'--max-num-scheduled-tokens',str(q),
          '--additional-config',json.dumps(dict(hyv4_flash_engram_cpu_offload=False)),
          '--tokenizer',str(BASE/'ref_tokenizer'),'--served-model-name','hy4-flash-int4-w4a8','--trust-remote-code',
          '--dtype','bfloat16','--quantization','compressed-tensors','--max-model-len','327680',
          '--gpu-memory-utilization','0.85','--kv-cache-dtype','fp8_ds_mla','--attention-backend','FLASHMLA_SPARSE',
          '--enable-prefix-caching','--language-model-only','--limit-mm-per-prompt','{"image":0,"video":0}',
          '--generation-config','vllm','--reasoning-parser','hy_v4','--no-async-scheduling',
          '--kernel-config','{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}',
          '--master-port',str(31100+start),'--data-parallel-rpc-port',str(31200+start),
          '--data-parallel-address','127.0.0.1']
    assert '--enable-expert-parallel' not in args and '--speculative-config' not in args
    assert args[args.index('--prefill-context-parallel-size')+1]=='1'
    assert 'hy4_flash_pcp' not in json.loads(args[args.index('--additional-config')+1])
    return flags,args
def run():
    tag=sys.argv[2]
    assert re.fullmatch(r'tp(2|4|8|16)_q[0-9]+_v[0-9]+',tag)
    t,q,start=map(int,sys.argv[3:6])
    assert tag.startswith(f'tp{t}_q{q}_v')
    root=BASE/tag/f'gpu{start}'
    assert root.resolve()==root and (root.parent/'owner').is_file() and not (root.parent/'STOP').exists()
    assert (root.parent/'owner').read_text().strip()==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    flags,cmd=make(root,t,start,q)
    if sys.argv[1]=='check':
        print(json.dumps(dict(env=flags,argv=cmd)));return
    assert sys.argv[1]=='serve' and Path('/.dockerenv').exists()
    assert not (BASE/'STOP').exists() and not (root/'STOP').exists()
    root.mkdir(mode=0o700)
    for key,value in flags.items():
        if value.startswith(str(root/'cc')+'/'):Path(value).mkdir(parents=True,mode=0o700)
    env={k:v for k,v in os.environ.items() if k.lower() not in ('all_proxy','http_proxy','https_proxy')
         and not k.startswith(('HY4_','HCU_HY4_','HCU_VLLM_HY4_','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))}
    env.update(flags)
    cancelled=False
    def mark(*_):
        nonlocal cancelled
        cancelled=True
    signal.signal(signal.SIGTERM,mark)
    signal.signal(signal.SIGINT,mark)
    with (root/'server.log').open('xb') as log:
        p=subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),'cli',*cmd],env=env,stdout=log,stderr=subprocess.STDOUT)
        (root/'start.json').write_text(json.dumps(dict(pid=p.pid,argv=cmd,env=flags,begin=time.time()),indent=2))
        while p.poll() is None:
            if cancelled or any((k/'STOP').exists() for k in (BASE,root.parent,root)):
                p.terminate()
                p.wait(timeout=180)
                break
            time.sleep(1)
        (root/'end.json').write_text(json.dumps(dict(end=time.time(),exit=p.returncode)))
        sys.exit(p.returncode)
if __name__=='__main__':
    if sys.argv[1]=='cli':
        sys.argv=sys.argv[2:]
        assert sys.argv[:3]==['vllm','serve',MODEL] and '--enforce-eager' in sys.argv
        sys.path.insert(0,str(BASE/'encode_bin'))
        from vllm.entrypoints.cli.main import main
        from parallel_prompt import install
        install()
        # CLI config resolution retries and discards the initial exception.
        import traceback
        import hcu_vllm_das.hyv4_flash_model_activation as activation
        fatal = activation._fatal
        def diagnose(message):
            if sys.exception() is not None:
                traceback.print_exc()
            return fatal(message)
        activation._fatal = diagnose
        sys.exit(main())
    run()
