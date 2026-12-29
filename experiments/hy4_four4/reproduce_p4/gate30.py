# SPDX-License-Identifier: Apache-2.0
"""Stage an isolated gate scheduling experiment against the qualified peak29 source."""
from pathlib import Path
import hashlib
BASE='5fc4fd3d545a1003787e26e0e71c942fd744789227b2d64f48b4580fa2ae62b2'
ATTN=Path('hcu_vllm_das/models/hy_v4_flash/attention.py')
TARGET='375e849fbd4d27ae3c9de7181698d9f98dd7df55c80f5a545cf6304aa9e9252a'
MODE='''
_GATE30 = os.getenv("HCU_HY4_FLASH_SWA_GATE30", "default")
if _GATE30 not in ("default", "serial", "equal"):
    raise ValueError("Invalid HCU_HY4_FLASH_SWA_GATE30")
_GATE30_SEEN = set()


@lru_cache(maxsize=None)
def _gate30_equal_stream(device):
    return torch.cuda.Stream(device=device, priority=0)


def _gate30_policy(owner, rows):
    if (_GATE30 == "default" or not 1024 <= rows <= 10240
            or owner.num_local_heads != 64 or not owner.is_window_layer
            or type(owner.indexer) is not FlashWindowIndexer
            or owner.indexer.window != 512 or not getattr(owner, "_gate29", False)):
        return "default"
    if _GATE30 not in _GATE30_SEEN:
        print("HY4_GATE30_HIT", os.getpid(), _GATE30, rows, flush=True)
        _GATE30_SEEN.add(_GATE30)
    return _GATE30


'''
BRANCH='''    policy = _gate30_policy(owner, hidden_states.shape[0])
    if policy == "serial":
        owner._indexer_and_attn(*args)
        _write_linear_gate(owner, hidden_states, gate)
        return
'''
def render(src):
    ref=src/ATTN
    if hashlib.sha256(ref.read_bytes()).hexdigest()!=BASE:raise ValueError('Review attention source')
    s=ref.read_text()
    for old,new in [('def _gate_attention_impl(',MODE.lstrip()+'def _gate_attention_impl('),
        ('    # Allocate both destinations',BRANCH+'    # Allocate both destinations'),
        ('    aux = _gate_stream(hidden_states.device)','    aux = (_gate30_equal_stream if policy == "equal" else _gate_stream)(hidden_states.device)')]:
        if s.count(old)!=1:raise ValueError(old)
        s=s.replace(old,new)
    compile(s,str(ATTN),'exec')
    if hashlib.sha256(s.encode()).hexdigest() != TARGET:
        raise ValueError('Unreviewed gate dispatch source')
    return s
