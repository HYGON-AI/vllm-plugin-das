# SPDX-License-Identifier: Apache-2.0
"""C16 trace-derived profiles: exact tie rules, score math, changing graph metadata."""
import importlib.util
from pathlib import Path
import sys
import pytest
import torch
REPO=Path(__file__).resolve().parents[2]
BASE=REPO/'adapter_extension/src/hcu_vllm_das/qwen4'
def load(name,p):
 spec=importlib.util.spec_from_file_location(name,p);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
oldtests=load('c16_deterministic_reference_tests',REPO/'tests/kernels/test_qwen4_qsa_deterministic_capture.py')
repair=oldtests.module
mqa=load('c16_mqa_qualified_tests',BASE/'compat033_qsa_kernels.py')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU required')
@pytest.mark.parametrize('columns',[1,511,512,513,13312,15360,16384,32768])
@pytest.mark.parametrize('pattern',['ties','all_equal','unique','infinities'])
def test_compact_exact(columns,pattern,monkeypatch):
 monkeypatch.setenv('HCU_QWEN4_QSA_COMPACT_SCAN','1')
 inputs,expected=oldtests.make_case(columns,pattern=pattern)
 torch.testing.assert_close(repair.repair_expand(*inputs),expected,atol=0,rtol=0)
@pytest.mark.parametrize('columns',[513,15360,32768])
def test_compact_graph_metadata(columns,monkeypatch):
 monkeypatch.setenv('HCU_QWEN4_QSA_COMPACT_SCAN','1')
 inputs,expected=oldtests.make_case(columns);out=torch.empty_like(expected)
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for _ in range(3):repair.repair_expand(*inputs,out=out)
 torch.cuda.current_stream().wait_stream(stream)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):repair.repair_expand(*inputs,out=out)
 replacement,expected=oldtests.make_case(columns,salt=17,pattern='unique')
 for t,v in zip(inputs,replacement):t.copy_(v)
 graph.replay();torch.cuda.synchronize();torch.testing.assert_close(out,expected,atol=0,rtol=0)
@pytest.mark.parametrize('columns',[513,15360])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float8_e4m3fn])
def test_mqa_geometry_exact_and_replay(columns,dtype,monkeypatch):
 torch.manual_seed(927);rows=257;page=544;npages=32;nreq=16
 q=(torch.randn(rows,4,128,device='cuda',dtype=torch.bfloat16)*.5).to(dtype)
 k=(torch.randn(npages,page,1,128,device='cuda',dtype=torch.bfloat16)*.5).to(torch.float8_e4m3fn)
 table=torch.arange(29,device='cuda',dtype=torch.int32)[None,:].repeat(nreq,1);table[3,4]=-1
 req=(torch.arange(rows,device='cuda')//17).int().clamp_max(15);req[-2:]=-1
 pos=torch.full((rows,),columns*4-1,device='cuda',dtype=torch.int64);pos[0]=0;pos[1]=2047
 lengths=torch.full((nreq,),columns*4,device='cuda',dtype=torch.int32);lengths[0]//=2
 def run(flag):
  monkeypatch.setenv('HCU_QWEN4_GFX936_QSA_MQA_PREFILL_N128',flag)
  return mqa.qsa_mqa_paged(q,k,table,req,pos,lengths,4,num_columns=columns)
 def compare(a,b):
  torch.testing.assert_close(a[1],b[1],atol=0,rtol=0)
  mask=torch.arange(columns,device='cuda')[None,:]<a[1][:,None]
  torch.testing.assert_close(a[0][mask],b[0][mask],atol=0,rtol=0)
 ref=run('0');actual=run('1');compare(actual,ref)
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for _ in range(3):run('1')
 torch.cuda.current_stream().wait_stream(stream)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):captured=run('1')
 q.copy_((torch.randn_like(q,dtype=torch.bfloat16)*.25).to(dtype));pos.sub_(7);req.copy_(req.roll(5));table[3,4]=7;lengths[1]//=2
 ref=run('0');graph.replay();torch.cuda.synchronize();compare(captured,ref)

@pytest.mark.parametrize('columns',[1,511,512,513,13312,15360,16384,32768])
@pytest.mark.parametrize('pattern',['ties','all_equal','unique','infinities'])
def test_sort_selected_exact(columns,pattern,monkeypatch):
 monkeypatch.setenv('HCU_QWEN4_QSA_SORT_SELECTED','1')
 inputs,expected=oldtests.make_case(columns,pattern=pattern)
 torch.testing.assert_close(repair.repair_expand(*inputs),expected,atol=0,rtol=0)
@pytest.mark.parametrize('columns',[513,15360,32768])
def test_sort_selected_graph_metadata(columns,monkeypatch):
 monkeypatch.setenv('HCU_QWEN4_QSA_SORT_SELECTED','1')
 inputs,expected=oldtests.make_case(columns,pattern='ties');out=torch.empty_like(expected)
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for _ in range(3):repair.repair_expand(*inputs,out=out)
 torch.cuda.current_stream().wait_stream(stream)
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):repair.repair_expand(*inputs,out=out)
 # Replay changes between slow ties path and fast unique-set path, including
 # causal tails, padded rows, invalid requests and sequence lengths.
 for pattern,salt in [('unique',17),('all_equal',29),('ties',43)]:
  replacement,expected=oldtests.make_case(columns,salt=salt,pattern=pattern)
  for t,v in zip(inputs,replacement):t.copy_(v)
  graph.replay();torch.cuda.synchronize()
  torch.testing.assert_close(out,expected,atol=0,rtol=0)
