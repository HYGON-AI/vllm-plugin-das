"""Each role and each profile gets a new, empty cache namespace without deleting anything."""
import os
import json
import time
from pathlib import Path

BASE = Path('/model_copy/chenhw5_hy4_night_20261216')
OLD = '/model_copy/chenhw5/hy4_flash_pd_20261213/cache_v4'
CACHE_VARS = dict(VLLM_CACHE_ROOT='vllm', TORCHINDUCTOR_CACHE_DIR='inductor',
                  TRITON_CACHE_DIR='triton', TMPDIR='tmp', XDG_CACHE_HOME='xdg',
                  TORCH_EXTENSIONS_DIR='torch_extensions', CUDA_CACHE_PATH='cuda',
                  MIOPEN_USER_DB_PATH='miopen_db', MIOPEN_CUSTOM_CACHE_DIR='miopen',
                  DG_JIT_CACHE_DIR='deep_gemm', FLASHINFER_WORKSPACE_BASE='flashinfer',
                  TORCH_HOME='torch', AMD_COMGR_CACHE_DIR='comgr')


def allocate(role,run):
    if role not in ('p','d') or run.resolve()!=run or BASE not in run.parents:
        raise ValueError('Outside dedicated run directory')
    cache=run/'cc'
    cache.mkdir(mode=0o700,parents=True,exist_ok=False)
    assert not list(cache.iterdir())
    kv={}
    for name,subdir in CACHE_VARS.items():
        sub=cache/subdir
        sub.mkdir(mode=0o700)
        kv[name]=str(sub)
    if role=='d':
        kv['HY4_FLASH_D_CACHE_HOME']=str(cache)
    os.environ.update(kv)
    os.environ['HY4_FRESH_CACHE']=str(cache)
    return cache


def evidence(role,env,args,run):
    cache=Path(env['HY4_FRESH_CACHE'])
    if cache.resolve()!=cache or cache!=run/'cc' or BASE not in cache.parents:
        raise RuntimeError('Unexpected compile directory')
    cc=Path(args['compilation_config']['cache_dir'])
    if cache not in cc.parents:
        raise RuntimeError('Compilation cache escaped role directory')
    values={name:env[name] for name in CACHE_VARS}
    if not all(cache/subdir==Path(values[name]) for name,subdir in CACHE_VARS.items()):
        raise RuntimeError('Unexpected inherited cache')
    files=[str(x.relative_to(cache)) for x in cache.rglob('*') if not x.is_dir()]
    meta=dict(role=role,created_ns=time.time_ns(),cache=str(cache),compile=str(cc),
              env=values,preexisting_files=files)
    with (run/'cold.json').open('x') as f:
        json.dump(meta,f,indent=2)
