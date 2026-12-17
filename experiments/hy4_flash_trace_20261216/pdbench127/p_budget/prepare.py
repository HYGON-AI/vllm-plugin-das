"""Produce isolated, hash-checked P-only variants. Never starts a service."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil

from policy import CONFIGS, WIDE

MOD = Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/ht_prefill_graph.py')
BASE = '15b7ae38a0b57e1072fd6c7b7219adbbae7480d4caed7e13756191d53a609f11'
OLD = '198aa6c96ca0acc9fa0c946682b0ae3073ef2dd49b8fdb208f112025c68e36ef'
NEW = '8aa00846b2cf33b7bb78d635a7b9c542f0c5537ec32f3c3a1745f0149a600287'
HERE = Path(__file__).resolve().parent


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def inventory(root, target):
    d={}
    for f in target.rglob('*'):
        if f.is_symlink():
            relative = f.relative_to(root)
            if (str(relative)!='adapter_extension/src/triton_tmp_dir/minimax31_prefill_triton.py'
                    or f.readlink() != Path('../hcu_vllm_das/parallel/minimax31_prefill_triton.py')
                    or f.resolve()!=root/'adapter_extension/src/hcu_vllm_das/parallel/minimax31_prefill_triton.py'):
                raise ValueError('unreviewed source alias')
        if f.is_file():
            d[str(f.relative_to(root))]=digest(f)
    return d


def once(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f'unreviewed source site {old}')
    return text.replace(old,new)


def render(mls, choice):
    tokens, seqs, _ = CONFIGS[choice]
    wide=int(tokens==65536)
    p = (mls/'p.py').read_text()
    s = (mls/'serve_role.py').read_text()
    # The expected argv and parsed engine settings are verified independently.
    p = once(p, '    argv = ref[\'argv\'].copy()', f"""    argv = ref['argv'].copy()
    for flag, old, value in [('--max-num-batched-tokens',40960,{tokens}),
                             ('--max-num-scheduled-tokens',40960,{tokens}),
                             ('--max-num-seqs',1024,{seqs})]:
        require(argv.count(flag)==1 and argv[argv.index(flag)+1]==str(old), 'P control mismatch')
        argv[argv.index(flag)+1]=str(value)""")
    p = once(p, "'--prefill-budget','40960'", f"'--prefill-budget','{tokens}'")
    p = once(p, "summary['max_num_batched_tokens']==40960", f"""summary['max_num_batched_tokens']=={tokens}
                and summary['max_num_scheduled_tokens']=={tokens}
                and summary['max_num_seqs']=={seqs} and summary['async_scheduling'] is False""")
    p = once(p, 'FLAGS = dict(', f"FLAGS = dict({WIDE}='{wide}', ")
    p = once(p, "env.update(DG_W4A8_MLS",f"env.update({WIDE}='{wide}', DG_W4A8_MLS")
    s = once(s, "choices=[8192, 16384, 32768, 40960], default=8192",f"choices=[{tokens}], required=True")
    s = once(s, "if opts.prefill_budget==40960 or opts.prefill_memory is not None:", "if opts.prefill_budget:")
    s = once(s, '40960 and --prefill-memory require','Experimental budget and --prefill-memory require')
    s = once(s, "args['max_num_seqs'] = 1024",f"args['max_num_seqs'] = {seqs}")
    s = once(s, "'max_num_batched_tokens': config.scheduler_config.",
             "'max_num_seqs': config.scheduler_config.max_num_seqs,\n            'max_num_batched_tokens': config.scheduler_config.")
    s = once(s, "'DG_W4A8_MLS', 'W4A8_HANG_FIX'",f"'{WIDE}', 'DG_W4A8_MLS', 'W4A8_HANG_FIX'")
    ast.parse(p)
    ast.parse(s)
    return {'p.py': p.encode(), 'serve_role.py':s.encode(), 'cold.py':(mls/'cold.py').read_bytes()}


def prepare(root, plugin):
    orig = root/'variants/p_n1_ef0832'
    mls = root/'mls_stage'
    dest = root/'variants/p_budget_ef0832'
    if any(p.resolve()!=p for p in (orig,mls,dest)) or dest.exists():
        raise ValueError('use an unmodified source and a fresh destination')
    manifest = orig/'inventory.json'
    if digest(manifest)!=BASE or digest(orig/MOD)!=OLD or digest(plugin/MOD)!=NEW:
        raise ValueError('adapter provenance')
    sources = inventory(orig, orig/'adapter_extension/src')
    if json.loads(manifest.read_bytes())!=sources:
        raise ValueError('base file mismatch')
    if inventory(root,mls)!=json.loads((HERE.parent/'mls_stage.json').read_bytes()):
        raise ValueError('unrecognized launch stage')
    data = {}
    for key in ('p19q32','p41q256','p65q256'):
        name = key+'_stage'
        if (root/name).exists() or (root/name).is_symlink():
            raise ValueError('destination exists')
        data[name] = render(mls,key)
    expected = {str(MOD):NEW}
    pins = {k:{k+'/'+n:sha256(s).hexdigest() for n,s in v.items()} for k,v in data.items()}
    new = dict(sources,**expected)
    raw = (json.dumps(new,sort_keys=True,indent=2)+'\n').encode()
    pins['adapter'] = sha256(raw).hexdigest()
    if pins!=json.loads((HERE/'pins.json').read_bytes()):
        raise ValueError('expected pinned artifacts')
    dest.mkdir(mode=0o700)
    for rel in sources:
        target=dest/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile((plugin if rel==str(MOD) else orig)/rel,target,follow_symlinks=False)
    if inventory(dest,dest/'adapter_extension/src')!=new:
        raise ValueError('candidate file mismatch')
    (dest/'inventory.json').write_bytes(raw)
    for k, files in data.items():
        d=root/k
        d.mkdir(mode=0o700)
        for filename, content in files.items():
            (d/filename).write_bytes(content)
        if inventory(root,d)!=pins[k]:
            raise ValueError('stage mismatch')
    return pins


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('plugin',type=Path)
    args=parser.parse_args()
    print(json.dumps(prepare(args.root.resolve(),args.plugin.resolve()),indent=2))
