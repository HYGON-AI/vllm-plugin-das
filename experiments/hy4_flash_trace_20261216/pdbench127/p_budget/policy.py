"""Isolated P16 controls. No changes to the client, model, EPLB or graph sizes."""
import re

# token budget, scheduler request cap, local padded workspace
CONFIGS = {
    'pmlsencode': (40960,1024,4608),
    'p19q32': (19456,32,1280),
    'p41q256': (40960,256,3072),
    'p65q256': (65536,256,4608),
}
# ON and OFF use the same plugin build, N1 placement and tokenizer.
MATCHED = {f'p{b}{switch}':f'p{b}q256' for b in (41,65) for switch in ('off','map')}
MATCHED.update(p19map='p19q32',p19off='p19q32')
WIDE = 'HCU_HY4_FLASH_PCP16_65K'


def command(control, choice):
    tokens, seqs, _ = CONFIGS[choice]
    argv = list(control)
    for key,expected,replacement in (('--max-num-batched-tokens',40960,tokens),
                                     ('--max-num-scheduled-tokens',40960,tokens),
                                     ('--max-num-seqs',1024,seqs)):
        if (argv.count(key) != 1 or argv.index(key)+1 >= len(argv)
                or argv[argv.index(key)+1] != str(expected)
                or any(v.startswith(key+'=') for v in argv)):
            raise ValueError(f'unexpected control {key}')
        argv[argv.index(key)+1] = str(replacement)
    return argv


def validate_active(state, log, choice, *, tiled=False):
    tokens, _, cap = CONFIGS[choice]
    if tiled:
        if choice!='p41q256':
            raise ValueError('unsupported tiled experiment')
        cap=64
    env = state['environment']
    if 'HSA_STATUS_ERROR' in log or 'KERNEL VMFault' in log:
        raise ValueError('device failure reported')
    if (state.get('phase') != 'service_starting' or state.get('error')
            or state.get('gpus') != ','.join(map(str, range(16)))
            or state['role'] != 'p' or state['engram_mode'] != 'ep16'
            or env.get('DG_W4A8_MLS') != '1' or env.get('W4A8_HANG_FIX') != '0'
            or env.get('W4A8_BM') != '64' or env.get('DG_MEGA_PEER_MEMORY') != 'ipc'
            or env.get(WIDE, '0') != ('1' if tokens == 65536 else '0')):
        raise ValueError('unexpected P16 runtime flags')
    starts = re.findall(r'\[rank (\d+)\] SymmBuffer W4A8-MLS \(ipc, cached_combine=0\): '
                        r'[^\r\n]*?ranks=16 experts=512 T_max=(\d+) topk=16 H=1536 IH=1536',log)
    if len(starts) != 16 or {(int(r),int(c)) for r,c in starts} != {(r,cap) for r in range(16)}:
        raise ValueError('missing or mismatched P16 MLS workspace')
