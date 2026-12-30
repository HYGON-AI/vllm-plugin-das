# SPDX-License-Identifier: Apache-2.0
"""Load Core Qwen4 after installing checkpoint-format compatibility."""

from ._diagnostics import check_failure

# Backend imports and hook installation can fail before the first forward.
try:
    from vllm.models.qwen4_exp.common import ngram_embedding
    from vllm.platforms import current_platform

    from . import ple

    ngram_embedding.Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(
        ple.from_quant_config
    )
    if current_platform.is_rocm():
        from vllm.models.qwen4_exp.amd import ple_layer

        from .fp8_ple import install as install_ple_precision
        from .ple_loader import HcuQwen4NGramEmbedding

        ple_layer.Qwen4ExpNGramEmbedding = HcuQwen4NGramEmbedding
        install_ple_precision(ple_layer.Qwen4ExpPLELayer)

        from .w4a8_policy import install_draft_config

        install_draft_config()

    from vllm.models.qwen4_exp import (
        Qwen4ExpForCausalLM as CoreQwen4ExpForCausalLM,
    )
    from vllm.models.qwen4_exp import (
        Qwen4ExpForConditionalGeneration as CoreQwen4ExpForConditionalGeneration,
    )
    from vllm.models.qwen4_exp import (
        Qwen4ExpMTP as CoreQwen4ExpMTP,
    )

    from .compat033_weights import install as install_expert_metadata

    install_expert_metadata()
except Exception as exc:
    check_failure(exc)
    raise


def _configure_target(model, config):
    from .w4a8_head import configure_head

    configure_head(model, config)
    if current_platform.is_rocm():
        from .ple_prefetch import configure

        configure(model.model, config)


class _PLECheckpointLoader:
    def __init__(self, *args, **kwargs):
        from .fp8_ple import reset_checkpoint_metadata

        reset_checkpoint_metadata()
        try:
            super().__init__(*args, **kwargs)
        except Exception as exc:
            check_failure(exc)
            raise

    def load_weights(self, weights):
        try:
            from .ple_loader import ple_checkpoint_loading

            with ple_checkpoint_loading(self):
                return super().load_weights(weights)
        except Exception as exc:
            check_failure(exc)
            raise

    def _hcu_ple_weight_update(self, action):
        try:
            from .ple_loader import ple_weight_update

            ple_weight_update(self, action)
        except Exception as exc:
            check_failure(exc)
            raise


class Qwen4ExpForCausalLM(_PLECheckpointLoader, CoreQwen4ExpForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        from .fp8_moe import local_config

        config = local_config(vllm_config)
        super().__init__(vllm_config=config, prefix=prefix)
        _configure_target(self, config)


class Qwen4ExpForConditionalGeneration(
    _PLECheckpointLoader, CoreQwen4ExpForConditionalGeneration
):
    def __init__(self, *, vllm_config, prefix=""):
        from .fp8_moe import local_config

        config = local_config(vllm_config)
        super().__init__(vllm_config=config, prefix=prefix)
        _configure_target(self.language_model, config)


def _project_hc_rows(project, hidden_states):
    if hidden_states.ndim != 3:
        return project(hidden_states)
    tokens, branches, width = hidden_states.shape
    projected = project(hidden_states.reshape(tokens * branches, width))
    return projected.reshape(tokens, branches, width)


class Qwen4ExpMTP(_PLECheckpointLoader, CoreQwen4ExpMTP):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not current_platform.is_rocm():
            return
        from functools import partial
        from vllm.model_executor.kernels.linear.scaled_mm.triton import (
            TritonInt8ScaledMMLinearKernel,
        )

        projection = getattr(self.model, "fc_hidden", None)
        scheme = getattr(projection, "scheme", None)
        if isinstance(getattr(scheme, "kernel", None), TritonInt8ScaledMMLinearKernel):
            if not projection.gather_output or projection.return_bias:
                raise ValueError("Expected gathered, bias-free MTP projection")
            projection.forward = partial(_project_hc_rows, projection.forward)
