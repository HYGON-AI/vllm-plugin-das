# SPDX-License-Identifier: Apache-2.0
"""Load upstream Qwen4 models after publishing plugin PLE overrides."""

from vllm.models.qwen4_exp.common import ngram_embedding
from vllm.platforms import current_platform

from . import ple

ngram_embedding.Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(
    ple.from_quant_config
)
if current_platform.is_rocm():
    from vllm.models.qwen4_exp.amd import ple_layer

    from .ple_amd import HcuQwen4NGramEmbedding

    ple_layer.Qwen4ExpNGramEmbedding = HcuQwen4NGramEmbedding
    from .fp8_ple import install as _install_fp8_ple

    _install_fp8_ple(ple_layer.Qwen4ExpPLELayer)
else:
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as nvidia_ngram

    from .ple_nvidia import HcuQwen4NGramEmbedding

    nvidia_ngram.Qwen4ExpNGramEmbedding = HcuQwen4NGramEmbedding

from vllm.models.qwen4_exp import (  # noqa: E402, F401
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpMTP,
)

# Keep 0.33 engine/cache ownership while publishing FP8 QSA from the plugin.
import vllm as _vllm
from packaging.version import Version as _Version
if current_platform.is_rocm() and _Version(_vllm.__version__).release[:2] == (0, 33):
    from .compat033_qsa import install as _install_compat033_qsa
    _install_compat033_qsa()
    from .compat033_weights import install as _install_compat033_weights
    _install_compat033_weights()
    from .compat033_mtp_padding import install as _install_mtp_padding
    _install_mtp_padding()

# Install the plugin-owned HCU decode hook before either model is constructed.
if current_platform.is_rocm():
    from vllm.models.qwen4_exp.amd import model as _amd_model, mtp as _amd_mtp
    from .low_latency import enable_qwen4_decode_lm_head

    _amd_model.enable_qwen4_exp_low_latency_gemm = enable_qwen4_decode_lm_head
    _amd_mtp.enable_qwen4_exp_low_latency_gemm = enable_qwen4_decode_lm_head

    from .startup_reservation import install_startup_reservation
    install_startup_reservation(_amd_model.Qwen4ExpForCausalLM)

    from .low_latency_greedy_rejection import enable as _enable_greedy_rejection
    _enable_greedy_rejection()

    from .low_latency_draft_counts import enable as _enable_draft_counts
    _enable_draft_counts()

    from .low_latency_input_prep import enable as _enable_input_prep_fusion
    _enable_input_prep_fusion()

    from .low_latency_step_metadata import enable as _enable_step_metadata_fusion
    _enable_step_metadata_fusion()
