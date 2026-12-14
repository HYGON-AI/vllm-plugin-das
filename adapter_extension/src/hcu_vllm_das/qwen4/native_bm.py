"""Independent Python AST clones; installed JIT body and globals never edited."""
import ast,hashlib,importlib,inspect
from pathlib import Path
CONFIGS={'bm32':32,'bm16':16}  # fixed before any GPU data; no search
EXPECTED='52f56188b2a08f1214dbe70e04235fb1260f94ffaaae2b5ab8f72f281643fad2'
def clone_sources(wrapper_source,metadata_source,bm):
    assert bm in (16,32)
    wt=ast.parse(wrapper_source);mt=ast.parse(metadata_source)
    targets=[n for n in ast.walk(wt) if isinstance(n,(ast.Assign,ast.AnnAssign)) and
        any(isinstance(x,ast.Name) and x.id=='BLOCK_M' for x in (n.targets if isinstance(n,ast.Assign) else [n.target]))]
    assert len(targets)==1 and isinstance(targets[0].value,ast.Constant) and targets[0].value.value==8
    loops=[n for n in ast.walk(mt) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='BLOCK_M']
    assert len(loops)==1 and ast.dump(loops[0].iter)==ast.dump(ast.List(elts=[ast.Constant(8)],ctx=ast.Load()))
    origw=ast.dump(wt,include_attributes=False);origm=ast.dump(mt,include_attributes=False)
    targets[0].value=ast.Constant(bm);loops[0].iter.elts[0]=ast.Constant(bm)
    ast.fix_missing_locations(wt);ast.fix_missing_locations(mt)
    wsrc=ast.unparse(wt);msrc=ast.unparse(mt)
    targets[0].value=ast.Constant(8);loops[0].iter.elts[0]=ast.Constant(8)
    assert ast.dump(wt,include_attributes=False)==origw
    assert ast.dump(mt,include_attributes=False)==origm
    # Exact AST round trip proves no arithmetic/launch/global modifications.
    return wsrc,msrc
def build():
    mod=importlib.import_module('vllm.model_executor.layers.mamba.ops.causal_conv1d')
    utils=importlib.import_module('vllm.v1.attention.backends.utils')
    assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==EXPECTED
    oldw=mod.causal_conv1d_fn;oldm=utils.compute_causal_conv1d_metadata;jit=mod._causal_conv1d_fwd_kernel
    origsrc=jit.src
    ws=inspect.getsource(oldw);ms=inspect.getsource(oldm)
    functions={};builders={};audit={}
    for name,bm in CONFIGS.items():
        wsrc,msrc=clone_sources(ws,ms,bm)
        wn=mod.__dict__.copy();mn=utils.__dict__.copy()
        exec(compile(wsrc,'<independent-native-wrapper-'+name+'>','exec'),wn)
        exec(compile(msrc,'<independent-native-metadata-'+name+'>','exec'),mn)
        functions[name]=wn['causal_conv1d_fn'];builders[name]=mn['compute_causal_conv1d_metadata']
        assert functions[name].__globals__['_causal_conv1d_fwd_kernel'] is jit
        assert functions[name].__globals__ is not mod.__dict__
        assert builders[name].__globals__ is not utils.__dict__
        audit[name]=dict(BLOCK_M=bm,BLOCK_N=256,num_warps='unchanged native default4',num_stages=2,
            wrapper_source=wsrc,metadata_source=msrc,only_localconst_and_list_element_changed=True,same_installed_JIT_identity=True)
    assert mod.causal_conv1d_fn is oldw and utils.compute_causal_conv1d_metadata is oldm
    assert jit.src==origsrc
    return functions,builders,dict(native_module_sha256=EXPECTED,
        native_JIT_source_sha256=hashlib.sha256(origsrc.encode()).hexdigest(),native_JIT_source=origsrc,
        metadata_original_sha256=hashlib.sha256(ms.encode()).hexdigest(),configs=audit,
        installed_globals_unchanged=True)
