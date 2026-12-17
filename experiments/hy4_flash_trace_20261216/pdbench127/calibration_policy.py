"""Flash-specific R0 mapping only. Avoid changing the core EPLB setting."""
import hashlib
import json
import os
from pathlib import Path


def selected(role, env=os.environ):
    key='HY4_FLASH_MAP_SOURCE'
    folder=Path(env[key])
    root=Path('/model_copy/chenhw5_hy4_night_20261216')
    if (role not in ('p','d') or folder.resolve()!=folder or not folder.is_dir()
            or root not in folder.parents or folder.name!='routes' or folder.parent.name!=role):
        raise ValueError('unexpected placement source')
    mode=env.get('HY4_FLASH_MAP_MODE')
    if mode=='record':
        if any(folder.iterdir()):
            raise ValueError('new record folder required')
        return dict(role=role,record_dir=str(folder))
    if mode!='apply':
        raise ValueError('unknown placement mode')
    file=folder/'placement.json'
    if file.resolve()!=file:
        raise ValueError('unexpected placement path')
    sha=hashlib.sha256(file.read_bytes()).hexdigest()
    if sha!=env['HY4_FLASH_MAP_SHA256']:
        raise ValueError('map changed')
    return dict(role=role,expert_map_path=str(file),sha256=sha)


def changed(extra,role,env=os.environ):
    if 'hy4_flash_static_eplb' in extra or 'hcu_static_eplb' in extra or not extra['hy4_flash_supernode16']:
        raise ValueError('unexpected EP topology')
    return dict(extra,hy4_flash_static_eplb=selected(role,env))


def update_argv(args,role,env=os.environ):
    out=list(args)
    idx=out.index('--additional-config')+1
    out[idx]=json.dumps(changed(json.loads(args[idx]),role,env),separators=(',',':'))
    return out


def validate(config,role):
    from hcu_vllm_das.models.hy_v4_flash import flash_static as fs
    opts=selected(role)
    if fs._options(config)!=opts:
        raise ValueError('placement dropped')
    print('FLASH_R0_CLI_OK',role,fs.__file__,flush=True)
