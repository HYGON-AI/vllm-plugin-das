"""Stage P16 step-local metadata trials on top of pinned AITER or DeepGEMM controls."""
from pathlib import Path
import json
import shutil
import sys

if __package__:
    from .dg_mqa_variant import BASES, MOD, all_files, digest
else:
    from dg_mqa_variant import BASES, MOD, all_files, digest

HERE = Path(__file__).resolve().parent


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("unexpected IndexPool source near " + before[:50])
    return text.replace(before, after)


def add_step(text, dg):
    text = replace(text, 'from .fullgraph_banks import scoring_max_seq_len',
                   'from .fullgraph_banks import scoring_max_seq_len\n'
                   'from .pcp_index_step import begin as begin_index_step, resolve_order')
    text = replace(text, '        self.varlen = self.use_mx_scales',
                   '        self.varlen = self.use_mx_scales\n'
                   '        self._index_order = resolve_order(vllm_config, config.layer_types, prefix)')
    text = replace(text, '        cache_keys, cache_positions = keys, positions',
                   '        step = None\n        cache_keys, cache_positions = keys, positions')
    text = replace(text, '''            cache_positions = pcp_causal_gather(
                positions.movedim(-1, 0), km.pcp
            ).movedim(0, -1)''', '''            if (self._index_order is not None
                    and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
                    and not torch.cuda.is_current_stream_capturing()):
                step = begin_index_step(context, self._index_order, positions, km.pcp,
                                        torch.cuda.current_stream(positions.device).cuda_stream,
                                        pcp_causal_gather)
                cache_positions = step.positions
            else:
                cache_positions = pcp_causal_gather(
                    positions.movedim(-1, 0), km.pcp
                ).movedim(0, -1)''')
    text = replace(text, '''        owner, logical, upper, live = prepare_query_metadata(
            km.query_start_loc, km.seq_lens, tokens, self.ratio
        )''', '''        if step is not None:
            owner, logical, upper, live = step.query(prepare_query_metadata, km, self.ratio)
        else:
            owner, logical, upper, live = prepare_query_metadata(
                km.query_start_loc, km.seq_lens, tokens, self.ratio
            )''')
    if dg:
        text = replace(text, 'self.logits_budget // width, select_groups,',
                       'self.logits_budget // width, select_groups, step=step,')
    return text


def add_pages(text):
    text = replace(text, 'width, chunk, select):', 'width, chunk, select, *, step=None):')
    return replace(text, '''    columns = torch.arange(width // 64, dtype=torch.int32, device=q.device)
    segments = _segments(table, owner, upper, cache.shape[0], columns)''',
                   '''    if step is None:
        columns = torch.arange(width // 64, dtype=torch.int32, device=q.device)
        segments = _segments(table, owner, upper, cache.shape[0], columns)
    else:
        columns, segments = step.pages(_segments, table, owner, upper, cache.shape[0], width)''')


def build(variants, plugin, bucket, trial):
    name, pin = BASES[bucket]
    dg = trial == 'p4drmap'
    if dg:
        name = f'p_dgmqa_{bucket}_ef0832_v2'
        pin = (HERE / f'dg_mqa_{bucket}.sha256').read_text().strip()
    elif trial != 'p4rmap':
        raise ValueError(trial)
    base = variants / name
    dest = variants / f'{trial}_{bucket}_ef0832'
    if variants.resolve() != variants or base.is_symlink() or dest.is_symlink():
        raise ValueError('unexpected path')
    if digest(base/'inventory.json') != pin:
        raise ValueError('unexpected control')
    files = all_files(base)
    if files != json.loads((base/'inventory.json').read_bytes()):
        raise ValueError('base drift')
    helper = 'pcp_index_step.py'
    indexer = 'compressed_indexer.py'
    scorer = 'indexpool_deepgemm.py'
    changes = {helper: (plugin/MOD/helper).read_text(),
               indexer: add_step((base/MOD/indexer).read_text(), dg)}
    if dg:
        changes[scorer] = add_pages((base/MOD/scorer).read_text())
    for file, text in changes.items():
        compile(text, file, 'exec')
    if not dest.exists():
        shutil.copytree(base, dest, symlinks=True)
        for file, text in changes.items():
            (dest/MOD/file).write_text(text)
        (dest/'inventory.json').write_text(json.dumps(all_files(dest), sort_keys=True, indent=2)+'\n')
    after = all_files(dest)
    delta = {k for k in set(after)|set(files) if files.get(k) != after.get(k)}
    if (delta != {str(MOD/f) for f in changes}
            or after != json.loads((dest/'inventory.json').read_bytes())
            or any((dest/MOD/f).read_text() != text for f, text in changes.items())):
        raise ValueError('unexpected step variant change')
    return digest(dest/'inventory.json')


if __name__ == '__main__':
    variants, plugin = map(Path, sys.argv[1:])
    print(json.dumps({t: {b: build(variants, plugin, b, t) for b in ('256k', '1m')}
                      for t in ('p4rmap', 'p4drmap')}, sort_keys=True, indent=2))
