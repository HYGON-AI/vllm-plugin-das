"""Create two P16/256K-only launchers changing capture sizes, leaving all weights and adapters fixed."""
import ast
import json
from pathlib import Path
import sys

from prepare import HERE, digest, once

PAIRS = {'p4goff':'p41q256_stage', 'p4gmap':'p41map_stage'}


def launch_source(original):
    code = once(original, "        args['max_model_len'] = MAXLEN", """        from p_graph_policy import wide_config
        args['compilation_config'] = wide_config(args['compilation_config'])
        args['max_model_len'] = MAXLEN""")
    code = once(code, "    argv = ref['argv'].copy()", """    require(os.environ.get('HY4_WIDE_P_GRAPH')=='1', 'explicit graph trial only')
    from p_graph_policy import wide_argv
    argv = ref['argv'].copy()""")
    if "    return update_argv(argv,'p')" in code:
        return once(code,"    return update_argv(argv,'p')","    return update_argv(wide_argv(argv),'p')")
    return once(code,'    return argv','    return wide_argv(argv)')


def build(lab):
    policy=HERE.parent/'p_graph_policy.py'
    if digest(policy)!=json.loads((HERE.parent/'pgraph_stage.json').read_text())['pgraph_stage/p_graph_policy.py']:
        raise ValueError('graph policy changed')
    stages={}
    for choice,control in PAIRS.items():
        root=lab/control
        stage=lab/(choice+'_stage')
        pins=(json.loads((HERE/'map_pins.json').read_text())['build'][control]
              if choice.endswith('map') else json.loads((HERE/'pins.json').read_text())[control])
        if (stage.exists() or stage.resolve()!=stage or root.resolve()!=root or
                {str(p.relative_to(lab)):digest(p) for p in root.rglob('*')
                 if p.is_file() and p.resolve()==p}!=pins):
            raise ValueError('check launcher and destination')
        files={Path(p).name:(lab/p).read_text() for p in pins}
        files['p.py']=launch_source(files['p.py'])
        files['serve_role.py']=once(files['serve_role.py'],'        with set_current_vllm_config(config):',"""        from p_graph_policy import WIDE
        actual=config.compilation_config
        if (actual.cudagraph_capture_sizes != WIDE or actual.max_cudagraph_capture_size != max(WIDE)
                or actual.cudagraph_mode.name != 'PIECEWISE'):
            raise ValueError('P16 capture-size control changed')
        with set_current_vllm_config(config):""")
        files[policy.name]=policy.read_text()
        stage.mkdir(mode=0o700)
        for name,content in files.items():
            ast.parse(content)
            (stage/name).write_text(content)
        stages[stage.name]={str(p.relative_to(lab)):digest(p) for p in stage.iterdir()}
    return stages

if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2,sort_keys=True))
