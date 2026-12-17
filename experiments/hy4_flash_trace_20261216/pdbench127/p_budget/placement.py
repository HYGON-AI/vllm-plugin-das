"""Rebuild the hashed R0 + NUMA + MLS overlay for matched P16 trials, offline."""
import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from prepare import HERE, MOD, digest, inventory, once

R0 = '51a1d849de7b73aa606bb303470c523a1030e50b'
REPLACE = ('core_moe.py', 'model.py')
ADD = ('flash_static.py', 'flash_static_calibration.py', 'flash_static_routing.py')
DEST = Path('variants/p_budget_r0_ef0832')


def mapped_stage(stage):
    p = once((stage/'p.py').read_text(), '    return argv', """    from calibration_policy import update_argv
    return update_argv(argv,'p')""")
    serve = once((stage/'serve_role.py').read_text(), '    for name, value in args.items():',
                 """    from calibration_policy import changed
    args['additional_config']=changed(args['additional_config'],opts.role)
    for name, value in args.items():""")
    serve = once(serve, '            validate_runtime(config)',
                 """            validate_runtime(config)
            from calibration_policy import validate
            validate(config,opts.role)""")
    ast.parse(p)
    ast.parse(serve)
    policy = HERE.parent/'calibration_policy.py'
    if digest(policy) != json.loads((HERE.parent/'r0_stage.json').read_bytes())['r0_stage/calibration_policy.py']:
        raise ValueError('different map policy')
    return {'p.py': p.encode(), 'serve_role.py': serve.encode(),
            'cold.py': (stage/'cold.py').read_bytes(), 'calibration_policy.py': policy.read_bytes()}


def plan(root, plugin):
    control = root/'variants/p_budget_ef0832'
    manifest = control/'inventory.json'
    pinned = json.loads((HERE/'pins.json').read_bytes())
    if (manifest.resolve() != manifest or digest(manifest) != pinned['adapter']
            or inventory(control,control/'adapter_extension/src') != json.loads(manifest.read_bytes())):
        raise ValueError('invalid budget base')
    files = json.loads(manifest.read_bytes())
    changes = {}
    for name in (*REPLACE,*ADD):
        path = str(MOD.parent/name)
        def source(rev):
            return subprocess.check_output(['git','-C',str(plugin),'show',rev+':'+path])
        if name in REPLACE:
            if sha256(source(R0+'^')).hexdigest() != files[path]:
                raise ValueError('R0 parent differs from control '+name)
        elif path in files:
            raise ValueError('unexpected prior R0 '+name)
        contents = source(R0)
        ast.parse(contents)
        changes[path] = contents
        files[path] = sha256(contents).hexdigest()
    raw = (json.dumps(files,sort_keys=True,indent=2)+'\n').encode()
    pins = {'adapter':sha256(raw).hexdigest()}
    stages = {}
    for budget, suffix in [('19','q32'), ('41','q256'), ('65','q256')]:
        base = 'p'+budget+suffix+'_stage'
        if (root/base).resolve()!=root/base or inventory(root,root/base)!=pinned[base]:
            raise ValueError('changed base launcher')
        name = 'p'+budget+'map_stage'
        stages[name] = mapped_stage(root/base)
        pins[name] = {name+'/'+k:sha256(v).hexdigest() for k,v in stages[name].items()}
    return pins, stages, changes, raw


def build(root,plugin):
    dest = root/DEST
    pins, stages, changes, raw = plan(root, plugin)
    expected = json.loads((HERE/'map_pins.json').read_bytes())
    if pins != expected['build']:
        raise ValueError('unexpected placement overlay')
    for d in (dest, *(root/k for k in stages)):
        if d.resolve() != d or d.is_symlink() or d.exists():
            raise ValueError('use a fresh destination')
    dest.mkdir(mode=0o700)
    for path in json.loads(raw):
        target = dest/path
        target.parent.mkdir(parents=True,exist_ok=True)
        if path in changes:
            target.write_bytes(changes[path])
        else:
            shutil.copyfile(root/'variants/p_budget_ef0832'/path,target,follow_symlinks=False)
    if inventory(dest, dest/'adapter_extension/src') != json.loads(raw):
        raise ValueError('placement overlay mismatch')
    (dest/'inventory.json').write_bytes(raw)
    for name, data in stages.items():
        d = root/name
        d.mkdir(mode=0o700)
        for filename,content in data.items():
            (d/filename).write_bytes(content)
        if inventory(root,d) != pins[name]:
            raise ValueError('placement launcher mismatch')
    return pins


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('plugin',type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.root.resolve(),args.plugin.resolve()),indent=2))
