# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real Core fusion loader with CT INT8 WK checkpoint values."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.sparse_attn_indexer import fuse_indexer_wk_weights_proj
from vllm.models.hy_v4.amd import model as native
from vllm.models.hy_v4.nvidia import mtp


@pytest.mark.parametrize("scale_first", [False, True])
def test_native_fusion_keeps_weight_address_and_quantized_rows(scale_first):
    # v0.36 loads WK and its scales separately and fuses after loading.
    # Exercise Core's generic quantized projection with a CPU reference leaf.
    weight = torch.tensor([[-128, -3, 5], [127, 1, -11]], dtype=torch.int8)
    scale = torch.tensor([[0.01], [0.125]], dtype=torch.float32)
    values = [("weight", weight), ("weight_scale", scale)]
    if scale_first:
        values.reverse()

    def apply(layer, x, bias):
        assert bias is None
        return x @ (layer.weight.float() * layer.weight_scale).to(x.dtype).T

    wk = NS(input_size_per_partition=3, quant_method=NS(apply=apply), **dict(values))
    output = torch.full((3, 3), float("nan"), dtype=torch.bfloat16)
    indexer = NS(wk=wk, weights_proj=NS(weight=torch.full((1, 3), 7.), quant_method=None),
                 wk_weights_proj=NS(weight=output))
    for multiplier in (1, 2):
        wk.weight_scale = scale * multiplier
        fuse_indexer_wk_weights_proj(indexer)
        assert indexer.wk_weights_proj.weight is output
        torch.testing.assert_close(output[:2], (weight.float() * wk.weight_scale).bfloat16())
        assert torch.all(output[2] == 7)


def test_native_loader_body_is_retained_without_global_mutation():
    from hcu_vllm_das.models.hy4_ct import HcuHY4CTBackbone, HcuHY4CTMTP
    assert HcuHY4CTBackbone.load_weights is native.HYV4Model.load_weights
    assert HcuHY4CTMTP.load_weights is mtp.HYV4MTP.load_weights


def test_ct_model_publication_is_explicit_and_defers_to_static(monkeypatch):
    from hcu_vllm_das import hy4_ct_model_activation as owner
    monkeypatch.setattr(owner, '_publication', None)
    monkeypatch.setattr(owner, '_registry', lambda: pytest.fail('Core registry touched'))
    for caps in [set(), {'hy4-ct-w4a8', 'hy4-static-eplb'}]:
        owner.activate(NS(requested_capabilities=caps, requested_extensions=set()))


def test_ct_model_publication_checks_both_owners_and_retains_health(monkeypatch):
    from hcu_vllm_das import hy4_ct_model_activation as owner
    from hcu_adapter.extensions import ExtensionCommitError
    monkeypatch.setattr(owner, '_publication', None)
    entries = {'HYV4ForCausalLM': NS(module_name='vllm.models.hy_v4', class_name='HYV4ForCausalLM'),
               'HYV4MTPModel': NS(module_name='foreign', class_name='Draft')}
    calls = []
    def register(arch, path):
        calls.append(arch)
        module, cls = path.split(':')
        entries[arch] = NS(module_name=module, class_name=cls)
    registry = NS(models=entries, register_model=register)
    monkeypatch.setattr(owner, '_registry', lambda: registry)
    ctx = NS(requested_capabilities={'hy4-ct-w4a8'}, requested_extensions=set())
    with pytest.raises(RuntimeError, match='owner'):
        owner.activate(ctx)
    assert not calls
    entries['HYV4MTPModel'] = NS(module_name='vllm.models.hy_v4', class_name='HYV4MTP')
    owner.activate(ctx)
    owner.activate(ctx)
    assert calls == ['HYV4ForCausalLM', 'HYV4MTPModel']
    entries['HYV4MTPModel'] = NS(module_name='foreign', class_name='Draft')
    with pytest.raises(ExtensionCommitError, match='owner'):
        owner.check_health()
