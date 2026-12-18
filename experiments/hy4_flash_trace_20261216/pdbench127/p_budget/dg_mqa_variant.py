"""Build p4dmap overlays offline, retaining the original controls byte-for-byte."""
import ast
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "token_ids"))
from overlay import MOD, digest, all_files

BASES = {
    "256k": ("p_budget_r0_ef0832", "1ce8a39e01839aac920eaba064c8302da24abd3dbe53fbb4913d6ca273c72f1e"),
    "1m": ("p_ch2_ef0832", "598dc5bd7048cd73250f13f8b2bf58755ba5f140b210932c0e51f6555b0b6931"),
}
INDEXER = "compressed_indexer.py"
SCORER = "indexpool_deepgemm.py"


def split_hooks(text):
    # Extract only the DeepGEMM additions. Keep the older AITER trial independent.
    lines = text.splitlines(keepends=True)
    hooks = {}
    for node in ast.walk(ast.parse(text)):
        if (isinstance(node, (ast.ImportFrom, ast.Assign, ast.If)) and
                lines[node.lineno-1].strip().startswith((
                    "from .indexpool_deepgemm import ", "self._dg_mqa = ",
                    "if (self._dg_mqa is not None"))):
            hooks[lines[node.lineno-2]] = ''.join(lines[node.lineno-1:node.end_lineno])
    if len(hooks) != 3:
        raise ValueError('missing or duplicated DeepGEMM hook')
    for block in hooks.values():
        text = text.replace(block, '', 1)
    return text, hooks


def build(variants, bucket, plugin):
    base_name, pin = BASES[bucket]
    base = variants / base_name
    dest = variants / f'p_dgmqa_{bucket}_ef0832_v2'
    if variants.resolve() != variants or dest.is_symlink() or base.is_symlink():
        raise ValueError('unexpected variant path')
    if digest(base / 'inventory.json') != pin:
        raise ValueError('unrecognized control')
    files = all_files(base)
    if files != json.loads((base / 'inventory.json').read_bytes()):
        raise ValueError('control drift')
    if str(MOD / SCORER) in files:
        raise ValueError('control includes trial')
    _, hooks = split_hooks((plugin / MOD / INDEXER).read_text())
    indexer = (base / MOD / INDEXER).read_text()
    for line, block in hooks.items():
        if indexer.count(line) != 1:
            raise ValueError('ambiguous anchor')
        indexer = indexer.replace(line, line + block)
    if split_hooks(indexer)[0] != (base / MOD / INDEXER).read_text():
        raise ValueError('unexpected edits')
    changes = {INDEXER: indexer, SCORER: (plugin / MOD / SCORER).read_text()}
    for name, text in changes.items():
        compile(text, name, 'exec')
    if not dest.exists():
        shutil.copytree(base, dest, symlinks=True)
        for name, text in changes.items():
            (dest / MOD / name).write_text(text)
        data = all_files(dest)
        (dest / 'inventory.json').write_text(json.dumps(data, sort_keys=True, indent=2)+'\n')
    data = all_files(dest)
    if data != json.loads((dest / 'inventory.json').read_bytes()):
        raise ValueError('trial drift')
    if {k for k in set(files)|set(data) if files.get(k)!=data.get(k)} != {str(MOD/k) for k in changes}:
        raise ValueError('trial escaped expected scope')
    if any((dest / MOD / n).read_text() != s for n, s in changes.items()):
        raise ValueError('different trial already staged')
    print(digest(dest / 'inventory.json'))


if __name__ == '__main__':
    build(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
