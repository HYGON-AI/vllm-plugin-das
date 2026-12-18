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
    ns={"ExtensionSpec":lambda **kw:S(**kw),"check_health":health,"install":lambda:None,
        "enabled":lambda:True}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"qwq-spec","exec"),ns)
    spec=ns["extension_spec"]()
    assert spec.api_version==1 and spec.name=="das-hcu-qwq-dense"
    assert spec.check_health is health and callable(spec.activate)
    assert spec.capabilities==frozenset({"qwq-dense-nn-silu"})
    spec.activate(S())
    ns["enabled"]=lambda:False
    assert ns["extension_spec"]().capabilities==frozenset()

def test_published_validation_evidence_excludes_private_paths_and_addresses():
    import json
    from pathlib import Path
    import re

    folder = Path(__file__).resolve().parents[2] / "docs/validation/qwq32b-v033"
    paths = list(folder.rglob("*"))
    assert any(path.name == "startup.log" for path in paths)
    private_path = re.compile(r"/(?:public\d*|home|root|tmp)/")
    private_address = re.compile(
        r"(?<![\d.])(?:10\.(?:\d{1,3}\.){2}\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"
    )

    def unique_object(pairs):
        names = [name for name, value in pairs]
        assert len(names) == len(set(names))
        return dict(pairs)

    for path in paths:
        if path.is_file():
            text = path.read_text()
            assert private_path.search(text) is None, str(path.relative_to(folder))
            assert private_address.search(text) is None, str(path.relative_to(folder))
            if path.suffix == ".json":
                json.loads(text, object_pairs_hook=unique_object)
