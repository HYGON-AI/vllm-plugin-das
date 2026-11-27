# SPDX-License-Identifier: Apache-2.0
"""Compiler admission and additional real Graph checks for optimized producers."""
import importlib.metadata
import pytest
import torch
from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant as fusion


@pytest.mark.parametrize('wrong',['triton','boltops',None])
def test_optimized_compiler_gate_preserves_known_build_only(monkeypatch,wrong):
    monkeypatch.setattr(fusion,'_lightop_rms_provider_supported',lambda device:True)
    versions={'triton':fusion._OPTIMIZED_TRITON_VERSION,'boltops':fusion._OPTIMIZED_BOLTOPS_VERSION}
    if wrong:versions[wrong]='unvalidated-build'
    monkeypatch.setattr(importlib.metadata,'version',lambda name:versions[name])
    fusion._optimized_producer_supported.cache_clear()
    try:assert fusion._optimized_producer_supported(torch.device('cuda'))==(wrong is None)
    finally:fusion._optimized_producer_supported.cache_clear()


def test_optimized_compiler_gate_requires_native_provider(monkeypatch):
    monkeypatch.setattr(fusion,'_lightop_rms_provider_supported',lambda device:False)
    monkeypatch.setattr(importlib.metadata,'version',lambda name:pytest.fail('queried compiler for unsupported provider'))
    fusion._optimized_producer_supported.cache_clear()
    try:assert not fusion._optimized_producer_supported(torch.device('cuda'))
    finally:fusion._optimized_producer_supported.cache_clear()


@pytest.mark.hcu
@pytest.mark.parametrize('width',[1536,3584,6144,7168])
@pytest.mark.parametrize('rows',[1,20,80])
def test_optimized_rms_keep_false_graph_with_changed_input_and_weight(monkeypatch,width,rows):
    if not torch.cuda.is_available():pytest.skip('HCU required')
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.rms_norm import HcuRMSNorm
    from vllm.config import VllmConfig,set_current_vllm_config
    from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant_kernels as kernels
    monkeypatch.setenv('VLLM_HCU_K3_FUSED_ACT_QUANT','1')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS','1')
    monkeypatch.setenv('VLLM_HCU_USE_FUSED_RMS_QUANT','1')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_RMS_NORM','1')
    with set_current_vllm_config(VllmConfig()):
        norm=HcuRMSNorm(width,dtype=torch.bfloat16).cuda().eval()
    norm._forward_method=norm.forward_hip
    torch.manual_seed(width+rows)
    x=torch.randn(rows,width,device='cuda',dtype=torch.bfloat16)
    norm.weight.data.uniform_(.5,1.5)
    calls=[];original=kernels.rms_quant
    def observed(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(kernels,'rms_quant',observed)
    def check(value):
        expected=per_token_quant_int8(norm(x))
        assert value[0] is None and torch.equal(value[1][0],expected[0])
        torch.testing.assert_close(value[1][1],expected[1],rtol=1e-6,atol=0)
    check(fusion.try_rms(norm,x,keep_output=False))
    with torch.cuda.graph(graph:=torch.cuda.CUDAGraph()):
        actual=fusion.try_rms(norm,x,keep_output=False)
    assert len(calls)==2,'optimized native path did not execute'
    x.mul_(.7);norm.weight.data.add_(.125)
    graph.replay();check(actual)


@pytest.mark.hcu
@pytest.mark.parametrize('beta,linear_beta',[(1.3,2.),(4.,25.),(4.,None)])
@pytest.mark.parametrize('rows',[1,20,80])
@pytest.mark.parametrize('amplitude',[1.,20.])
def test_optimized_tiled_situ_exact_bf16_and_quant_graph(monkeypatch,beta,linear_beta,rows,amplitude):
    if not torch.cuda.is_available():pytest.skip('HCU required')
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.model_executor.layers.quantization.kimi_k3_situ import SituAndMul
    from vllm_hcu.patch.worker.op_opt import _kimi_k3_activation_quant_kernels as kernels
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS','1')
    torch.manual_seed(rows+71)
    x=torch.randn(rows,12288,device='cuda',dtype=torch.bfloat16)*amplitude
    act=SituAndMul(beta,linear_beta)
    calls=[];original=kernels.situ_quant
    def observed(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(kernels,'situ_quant',observed)
    def launch():return fusion._launch(x,None,6144,kind=1,beta=beta,linear_beta=linear_beta,keep_output=True)
    def check(value):
        expected=act(x);q,scale=per_token_quant_int8(expected)
        assert torch.equal(value[0],expected) and torch.equal(value[1][0],q)
        torch.testing.assert_close(value[1][1],scale,rtol=1e-6,atol=0)
    check(launch())
    with torch.cuda.graph(graph:=torch.cuda.CUDAGraph()):actual=launch()
    assert len(calls)==2,'optimized tiled path did not execute'
    x.mul_(.7);graph.replay();check(actual)
