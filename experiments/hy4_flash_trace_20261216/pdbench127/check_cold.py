"""Test cache reuse rejection and both role-specific paths without starting vLLM."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import os
from unittest.mock import patch
import stage.cold as cold

def run():
    with TemporaryDirectory() as root, patch.dict(os.environ), patch.object(cold,'BASE',Path(root)):
        for profile in ['base256k','base1m']:
            for role in 'pd':
                path=Path(root)/profile/role
                new=cold.allocate(role,path)
                assert not any(p.is_file() for p in new.rglob('*'))
                args={'compilation_config':{'cache_dir':str(new/'vllm_compile/123')}}
                cold.evidence(role,os.environ,args,path)
                record=json.loads((path/'cold.json').read_text())
                assert not record['preexisting_files'] and record['role']==role
                try: cold.allocate(role,path)
                except FileExistsError: pass
                else: raise AssertionError('cache reused')
        path=Path(root)/'broken'
        cold.allocate('p',path)
        try: cold.evidence('p',os.environ,args,path)
        except RuntimeError: pass
        else: raise AssertionError('foreign cache')
    print('PASS four unique cache roots, existing cache and outside path rejected')

if __name__=='__main__':
    run()
