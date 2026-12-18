"""p4qmap = p4cmap plus a guarded compact IndexPool score/selection path."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'token_ids'))
from overlay import MOD, digest, all_files

PINS = {
    "compressed_indexer.py": "195e3761036e7f677ca380b2272dad74253acbd66ca7d7b08991ae4503256538",
    "indexpool_scored_prefix.py": "cdd85c23cf2ae3f50020eb36c2e07e4d911dacfd6c171a96fcd661266aba5821",
}


def legacy_source(plugin, name):
    text = (plugin/MOD/name).read_text()
    if name == 'compressed_indexer.py' and 'from .indexpool_deepgemm import' in text:
        if __package__:
            from .dg_mqa_variant import split_hooks
        else:
            from dg_mqa_variant import split_hooks
        text, _ = split_hooks(text)
    return text


def build(base, dest, plugin):
    if (dest.exists() or dest.resolve()!=dest or base.resolve()!=base or
            base in dest.parents or dest in base.parents):
        raise ValueError('expected a new isolated sibling')
    if digest(base/'inventory.json')!=(ROOT/'chunks.sha256').read_text().strip():
        raise ValueError('wrong p4cmap version')
    files = all_files(base)
    if files != json.loads((base/'inventory.json').read_bytes()):
        raise ValueError('base drift')
    for name, pin in PINS.items():
        if sha256(legacy_source(plugin, name).encode()).hexdigest() != pin:
            raise ValueError(name)
    if str(MOD/'indexpool_scored_prefix.py') in files:
        raise ValueError('control already includes selector')
    shutil.copytree(base, dest, symlinks=True)
    for name in PINS:
        text = legacy_source(plugin, name)
        if name == 'indexpool_scored_prefix.py':
            # The p41map stage clears inherited HCU_HY4_FLASH_P_MQA.
            # The trial-specific flag must be explicit. Never enable direct/strided here.
            old = 'mode = os.getenv("HCU_HY4_FLASH_P_MQA", "off")'
            new = 'mode = "compact" if os.getenv("HY4_COMPACT_TRIAL") == "1" else "off"'
            if text.count(old)!=1:
                raise ValueError('unexpected mode')
            text = text.replace(old, new)
        compile(text, name, 'exec')
        (dest/MOD/name).write_text(text)
    changed = all_files(dest)
    if {k for k in set(files)|set(changed) if files.get(k)!=changed.get(k)}!={str(MOD/p) for p in PINS}:
        raise ValueError('unexpected scope')
    (dest/'inventory.json').write_text(json.dumps(changed, sort_keys=True, indent=2)+'\n')
    print(digest(dest/'inventory.json'))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
