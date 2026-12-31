# SPDX-License-Identifier: Apache-2.0
"""Fixed expert placement with the existing standard target attention/PCP path."""
from ...hy4_constructor import bind_constructor
from ..hy4_static import HcuHY4StaticBackbone, HcuHY4StaticMoE
from . import model
from .attention import bind_stock_constructor


class HYV4StandardStaticDecoderLayer(model.HYV4StandardDecoderLayer):
    __init__ = bind_constructor(model.HYV4StandardDecoderLayer.__init__,
                               {'HYV4MoEFused': HcuHY4StaticMoE})


class HYV4StandardStaticTunedDecoderLayer(model.HYV4StandardTunedDecoderLayer):
    __init__ = bind_constructor(model.HYV4StandardTunedDecoderLayer.__init__,
                               {'HYV4MoEFused': HcuHY4StaticMoE})


_STATIC_MODEL_INIT = bind_stock_constructor(
    model._STOCK_MODEL_INIT,
    'c629c45638077b0c3f7634e1bf52979b5522c7acec8d113bc1da361125f537c0',
    {'HYV4DecoderLayer': HYV4StandardStaticDecoderLayer,
     'HYV4MoEFused': HcuHY4StaticMoE},
)
_STATIC_TUNED_MODEL_INIT = bind_stock_constructor(
    model._STOCK_MODEL_INIT,
    'c629c45638077b0c3f7634e1bf52979b5522c7acec8d113bc1da361125f537c0',
    {'HYV4DecoderLayer': HYV4StandardStaticTunedDecoderLayer,
     'HYV4MoEFused': HcuHY4StaticMoE},
)


class HYV4StandardStaticModel(model.HYV4StandardModel):
    __init__ = bind_constructor(model.HYV4StandardModel.__init__,
                               {'_BOUND_MODEL_INIT': _STATIC_MODEL_INIT,
                                '_BOUND_TUNED_MODEL_INIT': _STATIC_TUNED_MODEL_INIT})
    get_expert_mapping = HcuHY4StaticBackbone.get_expert_mapping

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        session = getattr(self, '_hcu_static_eplb_session', None)
        record_step = False
        if session is not None:
            # MRoPE positions have three axes; the token extent belongs to
            # the local inputs, including the padding mask Core publishes.
            rows = (inputs_embeds.shape[0] if inputs_embeds is not None
                    else input_ids.shape[0])
            record_step = session.prepare(rows)
        output = super().forward(input_ids, positions, intermediate_tensors,
                                 inputs_embeds)
        if record_step:
            session.step()
        return output
