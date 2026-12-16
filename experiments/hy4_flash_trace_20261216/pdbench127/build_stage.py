"""Build pinned variants of private launchers without editing the user's working tree."""
import hashlib
from pathlib import Path
import sys
project=Path('/home/chenhw5/hy4_project/hy4_flash_pd_20261213')
src=Path(__file__).resolve().parent.parent/'night127'
base=Path(__file__).resolve().parent/'stage'
dest='/model_copy/chenhw5_hy4_night_20261216'
def sub(s,a,b):
    assert s.count(a)==1, a
    return s.replace(a,b)
serve=(project/'serve_role.py').read_text()
assert hashlib.sha256(serve.encode()).hexdigest()=='6355822b1d26b57d3191e4cf1568cdd38358c1f146a13d88ae03d07935661a5e'
serve=sub(serve,'args.update(model=model, tokenizer=model,',f"args.update(model=model, tokenizer='{dest}/ref_tokenizer',")
serve=sub(serve,"    # Roles in separate processes",'''    if opts.role=='d':
        budget=int(os.environ.get('HY4_D_BUDGET','128'))
        if budget not in (72,128) or args['additional_config']['hy4_flash_ll_capacity']!=128:
            raise ValueError('Requires 128-slot LL transport')
        args['max_num_scheduled_tokens']=args['max_num_batched_tokens']=budget
        if os.environ.get('HY4_D_ROUTE','1')=='1':
            env['PATH'] = str(Path(__file__).parent/'bin')+':'+env['PATH']
    # Roles in separate processes''')
(base/'serve_role.py').write_text(serve)
p=(src/'p/launch.py').read_text()
p=sub(p,"('--tokenizer', MODEL)", "('--tokenizer', ROOT/'ref_tokenizer')")
p=sub(p,'    import serve_role','    sys.path.insert(0, str(Path(__file__).resolve().parent))\n    import serve_role')
(base/'p.py').write_text(p)
d=(src/'d/launch.py').read_text()
d=sub(d,'    return baseline',"""    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import serve_role
    ref = baseline.REFERENCE['roles']['d']['argv']
    ref[ref.index('--tokenizer')+1]=str(Path(__file__).resolve().parents[1]/'ref_tokenizer')
    for name in ('--max-num-batched-tokens', '--max-num-scheduled-tokens'):
        ref[ref.index(name)+1]=os.environ.get('HY4_D_BUDGET','128')
    return baseline""")
(base/'d.py').write_text(d)
p=sub(p, 'def run_p(run, check):',"""def run_p(run, check):
    global CACHE
    from cold import allocate
    CACHE=allocate('p',run)""")
p=sub(p,"CACHE = ROOT / 'p_cache'","CACHE = None")
(base/'p.py').write_text(p)
d=sub(d, '    leaf = "cli_check"', '''    from cold import OLD, allocate
    cache = allocate("d",root)
    current = base.REFERENCE["roles"]["d"]
    current["argv"] = [v.replace(OLD,str(cache)) for v in current["argv"]]
    current["environment"] = {k:v.replace(OLD,str(cache)) if isinstance(v,str) else v
                              for k,v in current["environment"].items()}
    leaf = "cli_check"''')
d=sub(d,'    base.run("d", work, a.check_only)', '''    # Standalone decode includes genuine, chunked prefill. Do not specialize
    # a new IndexPool for every growing sequence length during this phase.
    src=Path('/home/chenhw5/vllmhcu033/experiments/hy4_flash_share_20261212/prepare_dynamic_indexpool.py')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest!='4bfc64e67b65cdb94b9f58055035a6d1db58bb54e737cd238ea5fd10fae37527':
        raise ValueError("Recheck the IndexPool helper")
    spec=importlib.util.spec_from_file_location('hy4_d_dynamic_indexpool',src)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.activate(os.environ, root)
    kernels = Path(os.environ['PYTHONPATH'].split(os.pathsep)[0])/'hcu_adapter'/'kernels'
    meta = dict(helper=digest,role='d',dynamic_scalars=True,
                sources={name:hashlib.sha256((kernels/name).read_bytes()).hexdigest()
                         for name in helper._FILES})
    (root/'dynamic_indexpool.json').write_text(json.dumps(meta,indent=2))
    base.run("d", work, a.check_only)''')
(base/'d.py').write_text(d)
serve=sub(serve, "cache_root != Path('/model_copy/chenhw5/hy4_flash_pd_20261213/cache_v4')", "cache_root != ROOT.parent / 'cc' or cache_root.resolve()!=cache_root")
serve=sub(serve, '    if opts.check_only:\n        os.environ.update(env)',"""    from cold import evidence
    evidence(opts.role,env,args,ROOT if opts.role=='p' else ROOT.parent)
    if opts.check_only:
        os.environ.update(env)""")
(base/'serve_role.py').write_text(serve)
