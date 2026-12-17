"""Isolate P and D record/apply launches. No change to already running services."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    here=Path(__file__).resolve().parent
    if dest.name!='r0_stage' or dest.is_symlink():
        raise ValueError('expected a fresh r0_stage')
    pins=json.loads((here/'kit_sources.json').read_text())
    for k,h in pins.items():
        if k.startswith('stage/') and hashlib.sha256((here/k).read_bytes()).hexdigest()!=h:
            raise ValueError(k)
    shutil.copytree(here/'stage',dest,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(here/'calibration_policy.py',dest/'calibration_policy.py')

    def replace(name,marker,changed):
        f=dest/name
        text=f.read_text()
        if text.count(marker)!=1:
            raise ValueError(marker)
        text=text.replace(marker,changed)
        ast.parse(text)
        f.write_text(text)

    replace('p.py','    return argv',"""    from calibration_policy import update_argv
    return update_argv(argv,'p')""")
    replace('d.py','    return baseline',"""    from calibration_policy import update_argv
    ref[:]=update_argv(ref,'d')
    return baseline""")
    replace('serve_role.py','    for name, value in args.items():',"""    from calibration_policy import changed
    args['additional_config']=changed(args['additional_config'],opts.role)
    if opts.role=='d' and os.environ['HY4_FLASH_MAP_MODE']=='record':
        env['VLLM_MOE_SKIP_PADDING']='1'
    for name, value in args.items():""")
    replace('serve_role.py','            validate_runtime(config)',"""            validate_runtime(config)
            from calibration_policy import validate
            validate(config,opts.role)""")
    return {str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(dest.rglob('*')) if f.is_file()}


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
