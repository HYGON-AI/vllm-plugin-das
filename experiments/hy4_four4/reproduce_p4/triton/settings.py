# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib

MODEL = Path('hcu_vllm_das/models/hy_v4_flash')
CODE = MODEL / 'ihc_pre_norm_gfx938.py'
REFERENCE = 'f94719a9f89d8052717123f59d9d8c4eddf26e438e6380bc7565aae115ad8011'
CANDIDATE = 'b1da1f70f4c72638b2a96ffe4e8bc8e1984a3f8efbd78de669a5d38ea9f7ba7d'
HERE = Path(__file__).resolve().parent
STAGE = HERE / 'ihc_stage29.py'
# Do not retile K. The row-wise order of partial reductions is intentional.
CONFIG = {
    # MMAC layout is architecture- and Triton-dependent, check exactness on device.
    'post': [(32,32,4), (32,32,2), (32,16,2), (32,16,4), (16,16,1), (16,32,2), (64,16,4)],
    'pre': [(64,32,4), (64,32,2), (64,16,4), (64,16,2), (32,16,2), (32,32,2), (32,16,1)],
}


def key(cfg):
    return 'm%dn%dw%d' % cfg


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate(src):
    require(sha(src / CODE) == REFERENCE, 'Recheck reference source')
    require(sha(STAGE) == CANDIDATE, 'Recheck candidate source')

ROWS = (10172, 10220, 10178, 10218, 10166, 10222)
