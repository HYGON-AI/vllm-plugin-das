# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.hy4_direct_query import direct_attention


def test_direct_query(monkeypatch):
    from vllm.v1.worker import workspace

    q = torch.randn(3, 64, 256, dtype=torch.bfloat16)
    w = torch.randn(64, 192, 512, dtype=q.dtype)
    scratch = torch.empty(4, 64, 576, dtype=q.dtype)
    scratch[-1].fill_(1)
    output = torch.empty(3, 16384, dtype=q.dtype)
    meta = SimpleNamespace(hyv4_long_d576_prefill=True, num_actual_tokens=3,
                           num_decode_tokens=0)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    manager = SimpleNamespace(get_simultaneous=lambda: (scratch,))
    monkeypatch.setattr(workspace, 'current_workspace_manager', lambda: manager)

    class Base:
        def forward_impl(self, *args, **kwargs):
            return 'fallback'

    layer = direct_attention(Base)()
    layer.W_UK_T = w
    layer.use_pcp = True
    layer.q_pad_num_heads = None
    layer.kv_cache_dtype = 'auto'
    layer._use_sparse_mha = lambda _: False
    layer.impl = SimpleNamespace(dcp_world_size=1, is_sparse=True, workspace_specs=(),
                                 forward_mqa=lambda x, *_: (x, None))
    layer._v_up_proj = lambda x, out: out.fill_(1)
    args = (q, None, None, q, meta, output)
    assert layer.forward_impl(*args, q_dcp_replicated=None) is output
    proj = torch.bmm(q[:, :, :192].transpose(0, 1), w).transpose(0, 1)
    assert torch.equal(scratch[:3], torch.cat((proj, q[:, :, 192:]), dim=-1))
    assert scratch[-1].eq(1).all()
    layer.W_UK_T = w.float()
    assert layer.forward_impl(*args) == 'fallback'
    layer.W_UK_T = w.to('meta')
    assert layer.forward_impl(*args) == 'fallback'
    layer.W_UK_T = w
    assert layer.forward_impl(*args, output_scale=q) == 'fallback'
    meta.num_actual_tokens = 2
    assert layer.forward_impl(*args) == 'fallback'
    meta.num_actual_tokens = 3
    meta.hyv4_long_d576_prefill = False
    assert layer.forward_impl(*args) == 'fallback'


@pytest.mark.parametrize("weight", ["missing", None])
@pytest.mark.parametrize("n", [3071, 3072])
def test_direct_query_falls_back_without_projection_weight(n, weight):
    class ShapeOnly:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = torch.bfloat16

        def is_contiguous(self):
            return True

    class Base:
        def forward_impl(self, *args, **kwargs):
            return 'fallback'

    meta = SimpleNamespace(
        hyv4_long_d576_prefill=True, num_actual_tokens=n, num_decode_tokens=0
    )
    layer = direct_attention(Base)()
    if weight is None:
        layer.W_UK_T = None
    layer.use_pcp = True
    layer.q_pad_num_heads = None
    layer.kv_cache_dtype = 'auto'
    layer._use_sparse_mha = lambda _: False
    layer.impl = SimpleNamespace(dcp_world_size=1, is_sparse=True)
    q = ShapeOnly((n, 64, 256))
    output = ShapeOnly((n, 16384))
    kv_cache = ShapeOnly((n, 1, 576))
    assert layer.forward_impl(q, None, None, kv_cache, meta, output) == 'fallback'
