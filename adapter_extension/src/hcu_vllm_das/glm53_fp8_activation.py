# SPDX-License-Identifier: Apache-2.0
"""Public lazy model composition for GLM channel-FP8; no Core rebinding."""
import os
from hcu_adapter.extensions import ExtensionCommitError
from .adapter_api import adapter_module
ProcessLocalLifecycle=adapter_module("runtime_lifecycle").ProcessLocalLifecycle
op_disabled=adapter_module("kill_switch").op_disabled

MODULE='hcu_vllm_das.glm53_fp8_moe'
MODELS={'GlmMoeDsaForCausalLM':('GlmMoeDsaForCausalLM','Glm53ForCausalLM'),
        'DeepseekV32MTPModel':('DeepseekV32MTP','Glm53MTP')}
_lifecycle=ProcessLocalLifecycle(runtime_action='glm53-channel-fp8-models')
_publication=None
FACTOR='VLLM_HCU_GLM53_FP8_POLICY'
_policy_identity=None


def key(entry):
    return getattr(entry,'module_name',None),getattr(entry,'class_name',None)


def compile_factor():
    check_health()
    return _policy_identity


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        return
    registry,register,entries,pid=_publication
    from vllm import envs
    if (pid!=os.getpid() or op_disabled('vllm_aiter_fp8_moe')
            or envs.environment_variables.get(FACTOR) is not compile_factor
            or registry.register_model!=register
            or any(registry.models.get(arch) is not entry or key(entry)!=(MODULE,MODELS[arch][1])
                   for arch,entry in entries.items())):
        raise ExtensionCommitError('GLM channel FP8 model publication changed owner/policy')


def install():
    if op_disabled('vllm_aiter_fp8_moe'):
        if _publication is not None:
            check_health()
        raise RuntimeError('GLM channel FP8 provider is disabled')
    def publish():
        global _publication, _policy_identity
        from vllm.model_executor.models.registry import ModelRegistry as registry
        for arch,(original,owned) in MODELS.items():
            if key(registry.models.get(arch)) not in (('vllm.models.deepseek_v32',original),(MODULE,owned)):
                raise RuntimeError('GLM channel FP8 found foreign model owner: '+arch)
        from vllm import envs
        from pathlib import Path
        import hashlib
        from importlib.metadata import version
        factor_owner=envs.environment_variables.get(FACTOR)
        if factor_owner is not None and factor_owner is not compile_factor:
            raise RuntimeError('GLM FP8 compile factor has a foreign owner')
        here=Path(__file__).resolve().parent
        digest=hashlib.sha256()
        from importlib import import_module
        bridge=import_module('hcu_adapter.bridges.vllm_dsa_indexer')
        provider=import_module('hcu_adapter.features.dsa.hy4_sparse_indexer')
        if not callable(getattr(bridge,'bind_attention_indexer',None)) or not callable(getattr(provider,'get_operator',None)):
            raise RuntimeError('GLM DSA requires the paired Adapter indexer consumer API')
        for asset in (here/'glm53_fp8_moe.py',here/'moe/aiter_fp8.py',here/'moe/aiter_plans.py',
                      here/'models/glm_loop/hcu/local_sparse.py',
                      Path(bridge.__file__),Path(provider.__file__)):

            digest.update(asset.read_bytes())
        _policy_identity='glm53-ct-channel-fp8-v1:'+version('aiter')+':'+digest.hexdigest()
        register=registry.register_model
        try:
            for arch,(_,owned) in MODELS.items():
                if key(registry.models[arch])!=(MODULE,owned):
                    register(arch,MODULE+':'+owned)
            envs.environment_variables[FACTOR]=compile_factor
            _publication=registry,register,{arch:registry.models[arch] for arch in MODELS},os.getpid()
            check_health()
        except BaseException as error:
            raise ExtensionCommitError('GLM channel FP8 model publication failed') from error
    _lifecycle.run_once('glm53-channel-fp8-models',publish)
    check_health()


def extension_spec():
    from hcu_adapter.extensions import ExtensionSpec
    return ExtensionSpec(name='das-hcu-glm53-fp8',api_version=1,priority=96,
                         capabilities=frozenset({'glm53-channel-fp8'}),
                         activate=lambda context: install(),check_health=check_health)
