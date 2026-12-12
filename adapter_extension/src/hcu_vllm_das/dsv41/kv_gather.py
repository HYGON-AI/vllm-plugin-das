# SPDX-License-Identifier: Apache-2.0
"""Keep large SWA cache offsets 64-bit in the DSV4.1 ROCm gather."""

_CACHE_POINTER = 'k_cache_ptr'


def install():
    from vllm.models.deepseek_v41.common.ops import cache_utils

    kernel = cache_utils._dequantize_and_gather_k_one_pass_kernel
    triton = cache_utils.triton
    if (not isinstance(kernel, triton.runtime.JITFunction)
            or _CACHE_POINTER not in kernel.arg_names):
        raise RuntimeError('DSV4.1 ROCm KV gather has an incompatible Triton signature')

    pointer_index = kernel.arg_names.index(_CACHE_POINTER)
    if kernel.params[pointer_index].do_not_specialize:
        return False

    # ROCm can narrow the explicit int64 page offset to int32 when the
    # cache pointer is specialized for buffer loads. Only opt out for
    # this pointer so unrelated kernels keep their normal compilation.
    cache_utils._dequantize_and_gather_k_one_pass_kernel = triton.jit(
        kernel.fn,
        version=kernel.version,
        do_not_specialize=(*kernel.do_not_specialize, _CACHE_POINTER),
        do_not_specialize_on_alignment=kernel.do_not_specialize_on_alignment,
        debug=kernel.debug,
        noinline=kernel.noinline,
        launch_metadata=kernel.launch_metadata,
    )
    return True


def _stock_compressed_prefill_gathered():
    """Witness a successful tiled launch on the newly admitted stock path."""


def install_compressed_prefill_gather():
    from functools import wraps

    from vllm.models.deepseek_v41.amd import rocm

    from ..adapter_api import optional_adapter_module
    from ..dsa_prefill_pages import active_prefill_pages
    from .sparse_kv_dequant import try_paged_dequant_compressed

    original = rocm.dequantize_and_gather_k_cache
    if getattr(original, '_hcu_tiled_prefill', False):
        return
    module = optional_adapter_module('hcu_adapter.kernels.dsv41_prefill_kv_gather_triton')
    if module is None:
        return

    @wraps(original)
    def gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
               use_fnuz=False, max_gather_len=None):
        if gather_lens is None and not use_fnuz and max_gather_len is not None:
            pages = active_prefill_pages()
            cached_prefix = pages is not None and pages.has_cached_prefix
            admitted = cached_prefix or (offset == 0 and block_table.is_contiguous())
            if (admitted and offset == 0
                    and try_paged_dequant_compressed(
                        out, k_cache, seq_lens, block_table, block_size, max_gather_len)):
                if not cached_prefix:
                    return _stock_compressed_prefill_gathered()
                return
            # Core supplies the compressed chunk's CPU length upper bound.
            # Stock indexes packed block-table rows by their logical width.
            if (admitted
                    and module.try_gather_compressed_prefill(
                        out, k_cache, seq_lens, block_table, block_size, offset, max_gather_len)):
                if not cached_prefix:
                    return _stock_compressed_prefill_gathered()
                return
        return original(out, k_cache, seq_lens, gather_lens, block_table, block_size,
                        offset, use_fnuz, max_gather_len)

    gather._hcu_tiled_prefill = True
    rocm.dequantize_and_gather_k_cache = gather
