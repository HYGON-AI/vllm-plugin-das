"""Framework-free discovery is distinct from model/device qualification."""
import os
import subprocess
import sys
from pathlib import Path


def test_glm53_discovery_does_not_import_host_or_provider():
    script = r"""
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('torch','vllm','triton','aiter','lightop'):
            raise AssertionError('framework import during discovery: '+fullname)
sys.meta_path.insert(0,Block())
from hcu_vllm_das.glm53_fp8_activation import extension_spec
spec=extension_spec()
assert spec.name=='das-hcu-glm53-fp8'
assert spec.capabilities==frozenset({'glm53-channel-fp8'})
assert 'hcu_vllm_das.glm53_fp8_moe' not in sys.modules
print('DISCOVERY_OK')
"""
    env=dict(os.environ,HCU_ADAPTER_HOST='none',HIP_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='')
    p=subprocess.run([sys.executable,'-c',script],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=30)
    assert p.returncode==0,p.stdout+p.stderr
    assert 'DISCOVERY_OK' in p.stdout
