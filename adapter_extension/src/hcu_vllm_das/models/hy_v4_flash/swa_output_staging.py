"""Private SWA candidate: ask the callee for an owned output, then compact once.

No import activation, Core file edits, tensor arithmetic or vendor ABI changes.
GPU alias/lifetime/Graph and whole-model qualification remain required.
"""
import ast
import __future__
import hashlib
import inspect
import textwrap
import types


def without_staging(bound, expected_sha256):
    original=bound.__func__
    source=inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest()!=expected_sha256:
        raise ValueError('Reviewed Core prefill method changed')
    if original.__code__.co_freevars:
        raise ValueError('Core prefill now uses a closure; review required')
    tree=ast.parse(textwrap.dedent(source))
    assert len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
    method=tree.body[0]
    if method.decorator_list:raise ValueError('Core prefill decorators changed')
    count=0
    for node in ast.walk(method):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                and isinstance(node.func.value,ast.Name) and node.func.value.id=='self'
                and node.func.attr=='_bf16_flash_mla_kernel'):
            kw=next((v for v in node.keywords if v.arg=='out'),None)
            expected=ast.parse('padded_out[chunk.tokens_slice]',mode='eval').body
            if kw is None or ast.dump(kw.value)!=ast.dump(expected):
                raise ValueError('Core output staging expression changed')
            kw.value=ast.Constant(None)
            count+=1
    if count!=1:raise ValueError('Expected exactly one Core prefill staging call')
    ast.fix_missing_locations(tree)
    namespace=dict(original.__globals__)
    exec(compile(tree,'<hy4-swa-one-output-copy>','exec',
                 flags=__future__.annotations.compiler_flag),namespace)
    private=namespace[method.name]
    private.__defaults__=original.__defaults__
    private.__kwdefaults__=original.__kwdefaults__
    return types.MethodType(private,bound.__self__)


def bind(instance, expected_sha256):
    if (instance.num_heads!=64 or instance.kv_cache_dtype!='fp8_ds_mla'
            or instance.dcp_world_size!=1 or instance.pcp_world_size!=4
            or not getattr(instance,'_hcu_pcp_swa_k512',False)
            or getattr(instance,'_hcu_swa_resident512',None) is not None
            or instance._hcu_ops is None or instance._hcu_ops.supports_out):
        return False
    indexer=getattr(instance,'_indexer',None)
    if type(indexer).__name__!='FlashWindowIndexer' or getattr(indexer,'window',None)!=512:
        return False
    name='_forward_fp8_kv_separate_prefill_decode'
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl as CoreImpl
    original=types.MethodType(getattr(CoreImpl,name),instance)
    private=without_staging(original,expected_sha256)
    instance._hcu_swa_core_prefill = private
    instance._hcu_swa_output_staging=dict(enabled=True,removed='vendor output to padded staging',
        retained='vendor output to Core compact output',gpu_qualified=False)
    return True
