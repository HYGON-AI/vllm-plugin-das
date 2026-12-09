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
