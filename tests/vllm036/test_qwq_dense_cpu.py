"""Production-source CPU contracts; no device qualification."""
def test_nn_layout_bias_reload_and_scope():
    """CPU layout contracts for production NN functions, not device acceptance."""
    import ast
    from pathlib import Path
    import torch
    source = Path(__file__).resolve().parents[2]/"adapter_extension/src/hcu_vllm_das/qwq_dense.py"
    tree=ast.parse(source.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
           and n.name in {"nn_gemm","QwQNNMethod","is_target"}]
    ns={"torch":torch,"UnquantizedLinearMethod":object}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),"exec"),ns)
    from types import SimpleNamespace as S
    torch.manual_seed(42)
    count=0
    # QKV, gate/up and row widths, two rank slices, bias and reload.
    for n,k,axis in [(24,16,0),(32,16,0),(16,32,1)]:
        original=torch.randn(n,k,dtype=torch.bfloat16)
        for rank in range(2):
            shard=original.chunk(2,dim=axis)[rank].clone()
            layer=S(weight=torch.nn.Parameter(shard.clone()))
            method=ns["QwQNNMethod"]()
            identity=id(layer.weight)
            method.process_weights_after_loading(layer)
            assert id(layer.weight)==identity and layer.weight.stride(0)==1
            torch.testing.assert_close(layer.weight,shard,rtol=0,atol=0)
            x=torch.randn(3,shard.shape[1],dtype=torch.bfloat16)
            for bias in [None,torch.randn(shard.shape[0],dtype=torch.bfloat16)]:
                result=method._gemm_impl(layer,x,layer.weight,bias)
                reference=torch.nn.functional.linear(x,shard,bias)
                torch.testing.assert_close(result,reference,rtol=.02,atol=.03125)
                count+=1
            # Core loader semantics: copy logical checkpoint shard into same Parameter.
            reload=torch.randn_like(shard)
            with torch.no_grad(): layer.weight.copy_(reload)
            ptr=layer.weight.data_ptr()
            method.process_weights_after_loading(layer)
            assert layer.weight.data_ptr()==ptr
            torch.testing.assert_close(layer.weight,reload,rtol=0,atol=0)
            assert id(layer.weight)==identity
            count+=1
    cfg=S(model_config=S(model="/llm-models/QwQ-32B",hf_config=S(
     architectures=["Qwen2ForCausalLM"],hidden_size=5120,intermediate_size=27648,
     num_hidden_layers=64,num_attention_heads=40,num_key_value_heads=8)))
    assert ns["is_target"](cfg)
    cfg.model_config.model="Other-Qwen2"
    assert not ns["is_target"](cfg)
    print("CPU layout/bias/reload checks passed:",count,"; target isolation passed")

def test_lightop_silu_output_abi_and_input_preservation(monkeypatch):
    import ast,sys
    from pathlib import Path
    from types import ModuleType
    import torch
    source=Path(__file__).resolve().parents[2]/"adapter_extension/src/hcu_vllm_das/qwq_dense.py"
    nodes=[n for n in ast.parse(source.read_text()).body
           if isinstance(n,ast.FunctionDef) and n.name in {"lightop_silu","fake_silu"}]
    activation=ModuleType("lightop.activation")
    calls=[]
    def native(out,inp):
        calls.append((out,inp))
        out.fill_(7)
    activation.silu_and_mul_opt=native
    monkeypatch.setitem(sys.modules,"lightop",ModuleType("lightop"))
    monkeypatch.setitem(sys.modules,"lightop.activation",activation)
    ns={"torch":torch}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),"exec"),ns)
    for shape in [(2,16),(2,3,16)]:
        inp=torch.randn(shape,dtype=torch.bfloat16)
        saved=inp.clone()
        out=ns["lightop_silu"](inp)
        assert calls[-1][0] is out and calls[-1][1] is inp
        assert out.shape==(*shape[:-1],8) and out.dtype==inp.dtype
        assert out.device==inp.device and out.data_ptr()!=inp.data_ptr()
        torch.testing.assert_close(inp,saved,rtol=0,atol=0)
        assert ns["fake_silu"](inp).shape==out.shape
