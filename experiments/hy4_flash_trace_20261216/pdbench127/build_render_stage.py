"""Build an isolated stage for comparing renderer counts with the same server."""
import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path


def render_stage(dest: Path):
    root = Path(__file__).resolve().parent
    reference = json.loads((root/'kit_sources.json').read_text())
    def rewrite(name, before, after):
        path = dest/name
        text = path.read_text()
        if text.count(before) != 1:
            raise ValueError(f'Expected a single occurrence of {before!r}')
        text = text.replace(before, after)
        ast.parse(text)
        path.write_text(text)
    if dest.is_symlink() or dest.name != 'render_stage':
        raise ValueError('Use a fresh render_stage directory')
    for name, expected in reference.items():
        if name.startswith('stage/'):
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected
    shutil.copytree(root/'stage', dest, ignore=shutil.ignore_patterns('__pycache__'))
    # Full CLI validation on the authority side and the checked service launch.
    rewrite('serve_role.py', '    from cold import evidence', '''    if os.environ.get("HY4_RENDER_THREADS")=="4":
        argv.extend(["--renderer-num-workers", "4"])
    from cold import evidence''')
    rewrite('p.py', '    return argv', '''    if os.environ.get("HY4_RENDER_THREADS")=="4":
        argv.extend(["--renderer-num-workers", "4"])
    return argv''')
    rewrite('d.py', '    return baseline', '''    if os.environ.get("HY4_RENDER_THREADS")=="4":
        ref.extend(["--renderer-num-workers", "4"])
    return baseline''')
    # The original P launcher intentionally clears inherited experimental flags.
    # Restore only the explicit, validated compact option in dedicated trials.
    rewrite('p.py', '    os.environ.update(FLAGS,', '''    if os.environ.get("HY4_COMPACT_TRIAL")=="1":
        FLAGS["HCU_HY4_FLASH_P_MQA"] = "compact"
    os.environ.update(FLAGS,''')
    result = {str(path.relative_to(dest.parent)):hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(dest.rglob('*')) if path.is_file()}
    assert len(result) == sum(k.startswith('stage/') for k in reference)
    return result


if __name__ == '__main__':
    print(json.dumps(render_stage(Path(sys.argv[1])),indent=2))
