# SPDX-License-Identifier: Apache-2.0
"""HC prefill profiles through the actual upstream registered ops; no source edits."""
import importlib.util,sys
from pathlib import Path
import pytest,torch
from vllm.models.qwen4_exp.amd.ops import hc
P=Path(__file__).resolve().parents[2]/'adapter_extension/src/hcu_vllm_das/qwen4/low_latency_gfx936_hc_prefill.py'
spec=importlib.util.spec_from_file_location('_hc_prefill_production_test',P);candidate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU required')

@pytest.mark.parametrize('rows',[1,17,1024,1408,8190])
@pytest.mark.parametrize('shared',[True,False])
def test_norm_registered_op_exact_strides_and_graph(rows,shared,monkeypatch):
 torch.manual_seed(703+rows+shared)
 dtype=torch.bfloat16
 residual=torch.randn(rows*2,8192,device='cuda',dtype=dtype)[::2]
 block=torch.randn(rows*2,2048,device='cuda',dtype=dtype)[::2]
 injection=torch.randn(rows,272,device='cuda',dtype=dtype)[:,256:260]
 weight=torch.randn(2048 if shared else 8192,device='cuda',dtype=dtype)*.1
 original=hc._hc_combine_norm_kernel
 def ref():
  with monkeypatch.context() as patch:
   patch.setattr(hc,'_hc_combine_norm_kernel',original)
   return hc.hc_combine_norm(residual,block,injection,weight,1e-6,4)
 expected=ref()
 monkeypatch.setattr(hc,'_hc_combine_norm_kernel',candidate.CombineNormLaunch(original))
 def run():return hc.hc_combine_norm(residual,block,injection,weight,1e-6,4)
 actual=run()
 for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for _ in range(3):run()
 torch.cuda.current_stream().wait_stream(stream)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):captured=run()
 for salt in [1,2,3]:
  residual.copy_(torch.randn_like(residual)*(salt*.2));block.copy_(torch.randn_like(block)*.3);injection.copy_(torch.randn_like(injection)*(salt*3));weight.copy_(torch.randn_like(weight)*.1)
  # Include exact zeros and saturated sigmoid cases, without any hidden-state NaNs.
  if salt==2:residual[0].zero_();block[0].zero_();injection[0].fill_(100)
  expected=ref();graph.replay();torch.cuda.synchronize()
  for a,b in zip(captured,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
 assert candidate.audit()['counts']['norm_all_streams' if rows>=1024 else 'norm_fallback']>0
 print('HC_NORM_PRODUCTION_EXACT',dict(rows=rows,shared=shared,changed_graph_replays=3),flush=True)

@pytest.mark.parametrize('rows',[1,17,1024,1408,8190])
def test_gate_registered_op_exact_and_graph(rows,monkeypatch):
 torch.manual_seed(290+rows)
 x=torch.randn(rows*2,8192,device='cuda',dtype=torch.bfloat16)[::2]
 g=torch.randn(rows*2,8192,device='cuda',dtype=torch.bfloat16)[::2]
 original=hc._hc_gate_mix_kernel
 def ref():
  with monkeypatch.context() as patch:
   patch.setattr(hc,'_hc_gate_mix_kernel',original)
   return hc.hc_gate_mix(x,g,4)
 expected=ref();monkeypatch.setattr(hc,'_hc_gate_mix_kernel',candidate.GateMixLaunch(original))
 def run():return hc.hc_gate_mix(x,g,4)
 actual=run();torch.testing.assert_close(actual,expected,atol=0,rtol=0)
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for _ in range(3):run()
 torch.cuda.current_stream().wait_stream(stream)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):captured=run()
 for salt in [1,2,3]:
  x.copy_(torch.randn_like(x)*salt);g.copy_(torch.randn_like(g)*salt*5)
  expected=ref();graph.replay();torch.cuda.synchronize();torch.testing.assert_close(captured,expected,atol=0,rtol=0)
 print('HC_GATE_PRODUCTION_EXACT',dict(rows=rows,changed_graph_replays=3),flush=True)
