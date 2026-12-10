"""Provider-free contracts using the actual QwQ source bodies."""
import ast
from pathlib import Path
from types import SimpleNamespace as S
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"adapter_extension/src/hcu_vllm_das"

def function(path,name):
    return next(n for n in ast.parse(path.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name==name)

def test_qwq_model_scope():
    node=function(SRC/"qwq_dense.py","is_target")
    ns={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"qwq-scope","exec"),ns)
    values=dict(architectures=["Qwen2ForCausalLM"],hidden_size=5120,
                intermediate_size=27648,num_hidden_layers=64,
                num_attention_heads=40,num_key_value_heads=8)
    def accepted(model="/models/QwQ-32B",**changes):
        config=S(model_config=S(model=model,hf_config=S(**(values|changes))))
        return ns["is_target"](config)
    assert accepted()
    assert not accepted(model="/models/Qwen2-32B")
    assert not accepted(model="/mnt/qwq-experiments/DeepSeek-R1-Distill-Qwen-32B")
    assert not accepted(model="/mnt/qwq-experiments/Qwen2-32B")
    assert accepted(model="Qwen/QwQ-32B/")
    for field in ("hidden_size","intermediate_size","num_hidden_layers",
                  "num_attention_heads","num_key_value_heads"):
        assert not accepted(**{field:1})
    assert not accepted(architectures=["ForeignModel"])

def test_qwq_extension_declares_health_and_versioned_api():
    node=function(SRC/"qwq_activation.py","extension_spec")
    health=lambda:None
    ns={"ExtensionSpec":lambda **kw:S(**kw),"check_health":health,"install":lambda:None}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"qwq-spec","exec"),ns)
    spec=ns["extension_spec"]()
    assert spec.api_version==1 and spec.name=="das-hcu-qwq-dense"
    assert spec.check_health is health and callable(spec.activate)
    spec.activate(S())
