"""Build p4jmap as a two-file change on the pinned p4drmap stage."""
import json
from pathlib import Path
import shutil
import sys

if __package__:
    from .dg_mqa_variant import MOD, SCORER, all_files, digest
else:
    from dg_mqa_variant import MOD, SCORER, all_files, digest

HERE = Path(__file__).resolve().parent
HELPER = "indexpool_prefix_plan.py"


def adapter(text):
    # Leave the control's guard, shape/ABI checks, chunk limit and step cache intact.
    preamble, guard = text.split("def _segments(")
    _, scoring = guard.split("def score_deepgemm(")
    scoring, _ = scoring.split("    # Packed page = ")
    return (preamble +
            "from .indexpool_prefix_plan import plan_pages as _segments, score_plan\n\n\n"
            "def score_deepgemm(" +
            scoring.replace("    metadata, score = api\n", "") +
            "    return score_plan(api, q, cache, weights, upper, width, chunk, select, segments)\n")


def build(variants, plugin, bucket):
    base = variants / f'p4drmap_{bucket}_ef0832'
    dest = variants / f'p4jmap_{bucket}_ef0832'
    if base.resolve() != base or dest.resolve() != dest:
        raise ValueError('unexpected path')
    pin = json.loads((HERE/'index_step_pins.json').read_text())['p4drmap'][bucket]
    if digest(base/'inventory.json') != pin:
        raise ValueError('wrong step control')
    before = all_files(base)
    if before != json.loads((base/'inventory.json').read_bytes()) or str(MOD/HELPER) in before:
        raise ValueError('unreviewed control files')
    changes = {SCORER: adapter((base/MOD/SCORER).read_text()),
               HELPER: (plugin/MOD/HELPER).read_text()}
    for name, text in changes.items():
        compile(text, name, 'exec')
    if not dest.exists():
        shutil.copytree(base, dest, symlinks=True)
        for name, text in changes.items():
            (dest/MOD/name).write_text(text)
        (dest/'inventory.json').write_text(json.dumps(all_files(dest), sort_keys=True, indent=2)+'\n')
    after = all_files(dest)
    delta = {k for k in set(after)|set(before) if before.get(k) != after.get(k)}
    if (delta != {str(MOD/n) for n in changes}
            or after != json.loads((dest/'inventory.json').read_bytes())
            or any((dest/MOD/n).read_text() != s for n, s in changes.items())):
        raise ValueError('unexpected page variant change')
    return digest(dest/'inventory.json')


if __name__ == '__main__':
    variants, plugin = map(Path, sys.argv[1:])
    print(json.dumps({b: build(variants, plugin, b) for b in ('256k', '1m')}, sort_keys=True, indent=2))
