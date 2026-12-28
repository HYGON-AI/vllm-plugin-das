"""Dense HCU FA2 dispatch shared by non-paged and gathered attention."""

from collections.abc import Callable
from typing import Any

import torch


def run_dense_varlen(vendor: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    """Keep the public API unless DTK would read packed offsets during capture."""
    q, k = arguments.get("q"), arguments.get("k")
    cuq, cuk = arguments.get("cu_seqlens_q"), arguments.get("cu_seqlens_k")
    if (
        isinstance(q, torch.Tensor) and q.is_cuda
        and isinstance(k, torch.Tensor) and cuq is not None and cuk is not None
        and (q.shape[0] == cuq.shape[0] - 1 or k.shape[0] == cuk.shape[0] - 1)
        and torch.cuda.is_current_stream_capturing()
        and not (torch.is_grad_enabled() and any(
            t.requires_grad for t in (q, k, arguments["v"])
        ))
    ):
        import flash_attn

        # The public Python wrapper synchronizes for Q and K independently.
        # The HCU alias distinguishes the DTK wheel from upstream FA2.
        if (getattr(flash_attn, "__version__", None) == "2.8.4"
                and callable(getattr(flash_attn, "hg_flash_attn_varlen_func", None))):
            return _captured_varlen(arguments)
    return vendor(**arguments)


def _captured_varlen(arguments: dict[str, Any]) -> Any:
    """Run the installed inference ABI without the wrapper's device-to-host read.

    DTK 2.8.4 tries to narrow max_seqlen_q to one via torch.diff(...).all().item().
    During capture the Core bounds must stay valid for later replay lengths.
    This is only for local dense KV with zero dropout.
    """
    q = arguments["q"]
    if (arguments.get("dropout_p", 0) or arguments.get("q_v") is not None
            or arguments.get("cp_world_size", 1) != 1
            or arguments.get("block_table") is not None):
        raise ValueError("captured HCU varlen requires local dense inference")
    from flash_attn.flash_attn_interface import _flash_attn_varlen_forward

    scale = arguments.get("softmax_scale")
    left, right = arguments.get("window_size") or (-1, -1)
    out, lse, mask, _ = _flash_attn_varlen_forward(
        q, arguments["k"], arguments["v"], arguments["cu_seqlens_q"],
        arguments["cu_seqlens_k"], arguments["max_seqlen_q"],
        arguments["max_seqlen_k"], 0.0, q.shape[-1] ** -0.5 if scale is None else scale,
        arguments.get("causal", False), left, right, arguments.get("softcap", 0.0),
        arguments.get("alibi_slopes"), False,
        q_descale=arguments.get("q_descale"), k_descale=arguments.get("k_descale"),
        v_descale=arguments.get("v_descale"), s_aux=arguments.get("s_aux"),
        out=arguments.get("out"),
    )
    return (out, lse, mask) if arguments.get("return_attn_probs") else out
