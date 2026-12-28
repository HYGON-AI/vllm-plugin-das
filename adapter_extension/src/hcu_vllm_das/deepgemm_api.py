# SPDX-License-Identifier: Apache-2.0
"""Map local DeepGEMM paged logits APIs to a single non-MX FP8 contract."""


def resolve_paged_mqa():
    """Resolve once during setup. Never probe by launching a kernel under capture."""
    try:
        import deepgemm
        from deepgemm.version import version
        from hcu_adapter._base import Missing
    except ImportError:
        return None

    if version != "2.1.0":
        return None
    legacy = getattr(deepgemm, "paged_mqa_logits", None)
    if callable(legacy) and not isinstance(legacy, Missing):
        return legacy
    # In DTK 26.10, paged_mqa_logits is the module, not the callable.
    native = getattr(deepgemm, "fp8_fp4_paged_mqa_logits", None)
    if not callable(native) or isinstance(native, Missing):
        return None

    def paged_mqa(q, cache, weights, lengths, pages, width, *, clean_logits):
        if clean_logits:
            raise ValueError("DeepGEMM only defines logits within the causal prefix")
        return native((q, None), cache, weights, lengths.reshape(-1, 1), pages, None, width)

    return paged_mqa
