# SPDX-License-Identifier: Apache-2.0
"""Use the standard adaptive verification option for Flash DFly."""

def requested(spec):
    if spec is None or not spec.enable_adaptive_verification:
        return False
    target = spec.target_model_config
    mm = target.multimodal_config if target is not None else None
    if (spec.method != 'dfly'
            or target is None
            or target.hf_text_config.model_type != 'hy_v4_flash'
            or target.enforce_eager
            or spec.enforce_eager is True
            or spec.rejection_sample_method != 'standard'
            or (mm is not None and not mm.language_model_only)):
        raise ValueError('Flash adaptive DFly requires a text-only '
                         'Flash target, target/draft graphs and standard verification')
    return True
