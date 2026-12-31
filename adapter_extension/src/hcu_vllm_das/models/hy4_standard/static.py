# SPDX-License-Identifier: Apache-2.0
"""Fixed expert placement with the existing standard target attention/PCP path."""
from ... import static_eplb_runtime as static_eplb
from ...hy4_constructor import bind_constructor
from ..hy4_static import HcuHY4StaticBackbone, HcuHY4StaticMoE
from . import model


class HYV4StandardStaticDecoderLayer(model.HYV4StandardDecoderLayer):
    __init__ = bind_constructor(model.HYV4StandardDecoderLayer.__init__,
                               {'HYV4MoEFused': HcuHY4StaticMoE})


class HYV4StandardStaticTunedDecoderLayer(model.HYV4StandardTunedDecoderLayer):
    __init__ = bind_constructor(model.HYV4StandardTunedDecoderLayer.__init__,
                               {'HYV4MoEFused': HcuHY4StaticMoE})


class HYV4StandardStaticModel(model.HYV4StandardModel):
    decoder_layer_cls = HYV4StandardStaticDecoderLayer
    tuned_decoder_layer_cls = HYV4StandardStaticTunedDecoderLayer
    get_expert_mapping = HcuHY4StaticBackbone.get_expert_mapping

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        session = getattr(self, '_hcu_static_eplb_session', None)
        if session is not None:
            # MRoPE positions have three axes; the token extent belongs to
            # the local inputs, including the padding mask Core publishes.
            rows = (inputs_embeds.shape[0] if inputs_embeds is not None
                    else input_ids.shape[0])
            return static_eplb.calibration_forward(
                session, rows, super().forward, input_ids, positions, intermediate_tensors,
                inputs_embeds)
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
