"""Exp-private same-host monotonic boundaries; not a replacement for native metrics."""
import os, json, time, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
if 'W4A8_LONG_PROMPT_EXPERIMENT_ROOT' in os.environ: assert ROOT==Path(os.environ['W4A8_LONG_PROMPT_EXPERIMENT_ROOT'])

WORKERS={'probe': 1, 'base': 1, 'ids': 1, 'eight': 8, 'sixteen': 16, 'four': 4, 'pack': 1, 'mqa': 1, 'back': 1}
FAST={'probe','ids','eight','four','sixteen'}
PACK={'probe','pack'}
def state():
    return 'eight', True, False

def row_key(seq):
    return hashlib.blake2b(str(tuple(seq[-64:])).encode('ascii'), digest_size=16).hexdigest()

TRACE = os.getenv('DAS_QWEN4_HT_FRONT_SPANS')=='1'

def span(kind, **values):
    if TRACE:
        # Single line per boundary. No payload, no request identifiers or joining on prompt prefixes.
        data=dict(kind=kind,stamp=time.perf_counter_ns(),pid=os.getpid(),**values)
        os.write(2,('HT_FRONT '+json.dumps(data,separators=(',',':'))+'\n').encode())

def log(stage,kind,**values):
    if TRACE:
        span(kind,**{k:v for k,v in values.items() if k in ('submitted','start','done','workers','fast','key','tokens')})
