"""Create a separate launcher rather than touching active experiment sources."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    here=Path(__file__).resolve().parent
    if dest.name!='pgraph_stage' or dest.is_symlink():
        raise ValueError('Use an isolated folder')
    pins=json.loads((here/'kit_sources.json').read_text())
    for k,h in pins.items():
        if k.startswith('stage/'):
            assert hashlib.sha256((here/k).read_bytes()).hexdigest()==h
    shutil.copytree(here/'stage',dest,ignore=shutil.ignore_patterns('__pycache__','d.py','bin'))
    shutil.copyfile(here/'p_graph_policy.py',dest/'p_graph_policy.py')
    def change(file, marker, body):
        path=dest/file
        text=path.read_text()
        assert text.count(marker)==1
        text=text.replace(marker,body)
        ast.parse(text)
        path.write_text(text)
    change('p.py','    return argv','''    from p_graph_policy import wide_argv
    require(os.environ.get("HY4_WIDE_P_GRAPH")=="1", "opt-in P trial only")
    return wide_argv(argv)''')
    change('p.py',"        args['max_model_len'] = MAXLEN","""        from p_graph_policy import wide_config
        args['compilation_config'] = wide_config(args['compilation_config'])
        args['max_model_len'] = MAXLEN""")
    change('serve_role.py','        with set_current_vllm_config(config):','''        from p_graph_policy import WIDE
        if (config.compilation_config.cudagraph_capture_sizes != WIDE
                or config.compilation_config.max_cudagraph_capture_size != max(WIDE)
                or config.compilation_config.cudagraph_mode.name != "PIECEWISE"):
            raise ValueError('EngineConfig changed capture strategy')
        with set_current_vllm_config(config):''')
    return {str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(dest.rglob('*')) if f.is_file()}


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
