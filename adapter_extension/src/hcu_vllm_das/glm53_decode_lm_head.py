# SPDX-License-Identifier: Apache-2.0
"""Small-batch BF16 vocabulary projection for the GLM-5.3 IPC model."""

from functools import wraps

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import (
    LogitsProcessor,
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from vllm.triton_utils import tl, triton

logger = init_logger("vllm." + __name__)

HIDDEN = 4096
VOCAB = 154880
MAX_ROWS = 4


@triton.jit
def _glm53_skinny_head(X, W, Y, rows, K: tl.constexpr, N: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.arange(0, BM)
    word = tl.program_id(0) * BN + tl.arange(0, BN)
    col = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + col
        x = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < rows, other=0)
        w = tl.load(W + word[None, :] * K + k[:, None], word[None, :] < N, other=0)
        acc += tl.dot(x, w)
    tl.store(Y + row[:, None] * N + word[None, :], acc.to(tl.bfloat16),
             (row[:, None] < rows) & (word[None, :] < N))


def skinny_logits(hidden, weight):
    output = torch.empty((hidden.shape[0], VOCAB), device=hidden.device, dtype=torch.bfloat16)
    _glm53_skinny_head[(triton.cdiv(VOCAB, 64),)](
        hidden, weight, output, hidden.shape[0], HIDDEN, VOCAB, 16, 64, 128,
        num_warps=2, num_stages=1,
    )
    return output


def _bind_processor(processor):
    if getattr(processor, "_hcu_glm53_skinny_head", False):
        return
    original = processor._apply_head

    @wraps(original)
    def apply_head(head, hidden_states, embedding_bias=None):
        weight = getattr(head, "weight", None)
        if (hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
                and hidden_states.ndim == 2 and hidden_states.shape[1] == HIDDEN
                and 1 <= hidden_states.shape[0] <= MAX_ROWS and hidden_states.is_contiguous()
                and embedding_bias is None and processor.head_dtype in (None, torch.bfloat16)
                and type(head.quant_method) in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
                and isinstance(weight, torch.Tensor) and weight.device == hidden_states.device
                and weight.dtype == torch.bfloat16
                and weight.shape == (VOCAB, HIDDEN) and weight.is_contiguous()):
            return skinny_logits(hidden_states, weight)
        return original(head, hidden_states, embedding_bias)

    processor._apply_head = apply_head
    processor._hcu_glm53_skinny_head = True


def bind_skinny_heads(context):
    cfg = context.vllm_config
    parallel = cfg.parallel_config
    if (cfg.load_config.load_format != "ipc_cache"
            or (parallel.tensor_parallel_size, parallel.data_parallel_size,
                parallel.prefill_context_parallel_size) != (1, 8, 1)):
        return
    runner = context.worker.model_runner
    if cfg.speculative_config is None:
        raise RuntimeError("GLM-5.3 skinny LM head requires the MTP model")
    device = next(runner.model.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938":
        raise RuntimeError("GLM-5.3 skinny LM head requires gfx938")
    target = [layer for layer in runner.model.modules() if isinstance(layer, LogitsProcessor)]
    draft = [layer for layer in runner.speculator.model.modules()
             if isinstance(layer, LogitsProcessor)]
    if len(target) != 1 or len(draft) != 1:
        raise RuntimeError(f"GLM-5.3 expected one target and one MTP logits processor: {len(target)}, {len(draft)}")
    for processor in target + draft:
        _bind_processor(processor)
    logger.info("Enabled GLM-5.3 gfx938 skinny LM head for target and MTP")
