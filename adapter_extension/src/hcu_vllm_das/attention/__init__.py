"""HCU attention providers for the vLLM adapter extension."""

__all__ = ["HcuFlashAttentionBackend"]


def __getattr__(name: str):
    # The standalone gather and dense helpers also run without a vLLM install.
    if name == "HcuFlashAttentionBackend":
        from .flash_attn import HcuFlashAttentionBackend

        return HcuFlashAttentionBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
