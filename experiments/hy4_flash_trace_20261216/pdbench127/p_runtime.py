"""Verify the executed P16 command against owner evidence, not the input template."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def require(ok):
    if not ok:
        raise ValueError("inconsistent launch evidence")


def inspect(path):
    run=read(path/'state.json')
    stamp=read(path/'owner.json')
    # Verify the controller already checked the actual process, its launch
    # command and identity when the service reported ready.
    require(run['role']=='p' and stamp['role']=='p' and stamp['host']=='pod2c2')
    require(run['gpus']==','.join(map(str,range(16))) and run['engram_mode']=='ep16')
    argv=run['argv']
    def flag(k):
        require(argv.count('--'+k)==1)
        return argv[argv.index('--'+k)+1]
    require('--enable-expert-parallel' in argv and '--speculative-config' not in argv)
    info={k:flag(k) for k in ('tensor-parallel-size','prefill-context-parallel-size',
        'data-parallel-size','max-num-seqs','max-num-scheduled-tokens','max-num-batched-tokens',
        'attention-backend','moe-backend','max-model-len','quantization','kv-cache-dtype')}
    require(info['prefill-context-parallel-size']=='16' and info['tensor-parallel-size']=='1'
            and info['data-parallel-size']=='1' and info['moe-backend']=='deep_gemm_mega_moe')
    added=json.loads(flag('additional-config'))
    kv=json.loads(flag('kv-transfer-config'))
    require(kv['kv_role']=='kv_producer' and kv['kv_connector']=='MooncakeConnector')
    placement=added.get('hy4_flash_static_eplb')
    options=read(path/'progress.json')['options']
    if placement:
        digest=hashlib.sha256(Path(placement['expert_map_path']).read_bytes()).hexdigest()
        require(digest==placement['sha256']==options['HY4_FLASH_MAP_SHA256'])
    graph=json.loads(flag('compilation-config'))
    normalized=[s.replace(str(path.resolve()),'$RUN') for s in argv]
    cleaned=json.loads(normalized[argv.index('--additional-config')+1])
    cleaned.pop('hy4_flash_static_eplb',None)
    normalized[argv.index('--additional-config')+1]=json.dumps(cleaned,sort_keys=True)
    return dict(tag=path.parent.name,model=Path(argv[2]).name,gpus=run['gpus'],ep=True,
           engram=run['engram_mode'],flags=info,dfly=False,kv_role=kv['kv_role'],
           connector=kv['kv_connector'],graph_buckets=graph['cudagraph_capture_sizes'],
           offline_eplb_sha256=placement['sha256'] if placement else None,
           parallel_tokenizer=options.get('HY4_PARALLEL_PROMPT')=='1',
           numa_requested=options.get('HY4_P_N1')=='1',
           argv_sha256_except_eplb_and_run_dir=hashlib.sha256(json.dumps(normalized).encode()).hexdigest())


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1]).resolve()),indent=2))
