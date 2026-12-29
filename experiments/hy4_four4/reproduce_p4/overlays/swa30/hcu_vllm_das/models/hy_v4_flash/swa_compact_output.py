"""Private compact-output experiment for Core FP8 sparse prefill.

Instead of having Core write into the padded H64 staging buffer and then copy
each chunk into the compact `attn_out` buffer, route the private resident
kernel output directly into `attn_out[chunk.tokens_slice]` and drop the
trailing copy.  The exact installed Core method is AST-patched by SHA256 and
only bound when the resident32/resident512 private paths are active.

No installed files are edited; the canonical method object remains untouched.
GPU bit-exact/lifetime/Graph and whole-model qualification remain required.
"""
import ast
import __future__
import hashlib
import inspect
import textwrap
import types


def _is_name(node, expected):
    return isinstance(node, ast.Name) and node.id == expected


def without_compact_copy(bound, expected_sha256):
    original = bound.__func__
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != expected_sha256:
        raise ValueError('Reviewed Core prefill method changed')
    if original.__code__.co_freevars:
        raise ValueError('Core prefill now uses a closure; review required')
    tree = ast.parse(textwrap.dedent(source))
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    method = tree.body[0]
    if method.decorator_list:
        raise ValueError('Core prefill decorators changed')

    expected_slice = ast.parse('chunk.tokens_slice', mode='eval').body

    def is_tokens_slice(node):
        return (isinstance(node, ast.Attribute)
                and ast.dump(node) == ast.dump(expected_slice))

    call_count = 0
    for node in ast.walk(method):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and _is_name(node.func.value, 'self')
                and node.func.attr == '_bf16_flash_mla_kernel'):
            kw = next((v for v in node.keywords if v.arg == 'out'), None)
            if (kw is None or not isinstance(kw.value, ast.Subscript)
                    or not _is_name(kw.value.value, 'padded_out')
                    or ast.dump(kw.value.slice) != ast.dump(expected_slice)):
                raise ValueError('Core output staging expression changed')
            replacement = ast.Subscript(
                value=ast.Name(id='attn_out', ctx=ast.Load()),
                slice=kw.value.slice,
                ctx=ast.Load(),
            )
            kw.value = replacement
            call_count += 1
    if call_count != 1:
        raise ValueError('Expected exactly one Core prefill staging call')

    removed = 0
    for parent in ast.walk(method):
        for field, value in ast.iter_fields(parent):
            if not isinstance(value, list):
                continue
            for index, child in enumerate(value):
                if (isinstance(child, ast.Expr)
                        and isinstance(child.value, ast.Call)
                        and isinstance(child.value.func, ast.Attribute)
                        and child.value.func.attr == 'copy_'
                        and isinstance(child.value.func.value, ast.Subscript)
                        and _is_name(child.value.func.value.value, 'attn_out')
                        and is_tokens_slice(child.value.func.value.slice)
                        and len(child.value.args) == 1
                        and _is_name(child.value.args[0], 'chunk_out')):
                    value[index] = ast.Pass()
                    removed += 1
    if removed != 1:
        raise ValueError('Expected exactly one Core prefill compact copy')

    namespace = dict(original.__globals__)
    from .swa_step_reuse import wire
    wire(method, namespace, bound.__self__)
    ast.fix_missing_locations(tree)
    exec(compile(tree, '<hy4-swa-compact-output>', 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    private = namespace[method.name]
    private.__defaults__ = original.__defaults__
    private.__kwdefaults__ = original.__kwdefaults__
    return types.MethodType(private, bound.__self__)


def bind(instance, expected_sha256):
    if (instance.kv_cache_dtype != 'fp8_ds_mla'
            or instance.dcp_world_size != 1 or instance.pcp_world_size != 4
            or instance._hcu_ops is None or instance._hcu_ops.supports_out):
        return False
    heads = instance.num_heads
    if heads == 64:
        if (getattr(instance, '_hcu_swa_resident512', None) is None
                or not getattr(instance, '_hcu_pcp_swa_k512', False)):
            return False
        indexer = getattr(instance, '_indexer', None)
        if (type(indexer).__name__ != 'FlashWindowIndexer'
                or getattr(indexer, 'window', None) != 512):
            return False
    elif heads == 32:
        if (getattr(instance, '_hcu_dsa_resident32', None) is None
                or not getattr(instance, '_hcu_p_dsa_resident_prefill', False)):
            return False
    else:
        return False
    name = '_forward_fp8_kv_separate_prefill_decode'
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl as CoreImpl
    original = types.MethodType(getattr(CoreImpl, name), instance)
    private = without_compact_copy(original, expected_sha256)
    instance._hcu_swa_core_prefill = private
    instance._hcu_swa_compact_output = dict(
        enabled=True,
        removed='padded output staging and trailing Core compact copy',
        retained='resident direct write to Core compact output',
        gpu_qualified=False,
    )
    return True
