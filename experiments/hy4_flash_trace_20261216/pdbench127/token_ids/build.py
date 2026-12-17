"""Build a local CPython helper explicitly, never at worker startup."""
import argparse
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory


def build(dest):
    if sys.implementation.name != 'cpython' or sysconfig.get_config_var('Py_GIL_DISABLED'):
        raise RuntimeError('requires GIL-enabled CPython')
    include = sysconfig.get_path("include")
    src = Path(__file__).with_name('_hy4_ids.c')
    name = '_hy4_ids' + sysconfig.get_config_var("EXT_SUFFIX")
    dest.mkdir(exist_ok=True, parents=True)
    path = dest/name
    # Hard link in the same directory to refuse overwriting existing artifacts.
    with TemporaryDirectory(dir=dest) as temp:
        output = Path(temp)/name
        subprocess.run([*shlex.split(sysconfig.get_config_var('CC')),
                        '-std=c11', '-Wall', '-Wextra', '-Werror', '-O3', '-shared', '-fPIC',
                        '-I', include, str(src), '-o', str(output)], check=True)
        path.hardlink_to(output)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    print(build(parser.parse_args().dest))
