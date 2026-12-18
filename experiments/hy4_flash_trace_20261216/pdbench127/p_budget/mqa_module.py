"""Load a staged scoring leaf with its sibling helpers, without importing vLLM."""
import hashlib
import importlib.util
from pathlib import Path
import sys


def load_scorer(file):
    source = Path(file).resolve()
    name = '_hy4_p_' + hashlib.sha256(str(source).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(
        name, source, submodule_search_locations=[str(source.parent)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + '.'):
                del sys.modules[key]
    return mod
