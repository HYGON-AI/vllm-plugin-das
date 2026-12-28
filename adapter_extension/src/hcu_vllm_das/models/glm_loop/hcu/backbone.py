# SPDX-License-Identifier: Apache-2.0
"""Reuse the DSA classes selected by Core's platform entry point."""
from importlib import import_module

from vllm.models.deepseek_v32 import DeepseekV32ForCausalLM, DeepseekV32MTP

# The platform package exports the LM and MTP classes, but not their blocks.
# Resolve both from the same implementation as the public entry points.
_model = import_module(DeepseekV32ForCausalLM.__module__)
_draft = import_module(DeepseekV32MTP.__module__)
DeepseekV32Model = _model.DeepseekV32Model
DeepseekV32DecoderLayer = _model.DeepseekV32DecoderLayer
DeepseekV32MLAAttention = _model.DeepseekV32MLAAttention
DeepseekV32MultiTokenPredictor = _draft.DeepseekV32MultiTokenPredictor
DeepseekV32MultiTokenPredictorLayer = _draft.DeepseekV32MultiTokenPredictorLayer
