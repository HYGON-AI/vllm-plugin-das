"""Local fused SiLU fast path for the guarded HT intermediate rows."""
import os
from .ct_ht_valid_silu import fused_local


class LocalActivationCheck:
    def __init__(self):
        enabled = os.environ.get('DAS_QWEN4_HT_GROUP_GLU') == '1'
        self.state = 'active' if enabled else 'native'
        self.warps = 1 if enabled else 0
        self.active = 0

    def apply(self, x, ids):
        self.active += 1
        return fused_local(x, ids, warps=self.warps)


activation=LocalActivationCheck()
