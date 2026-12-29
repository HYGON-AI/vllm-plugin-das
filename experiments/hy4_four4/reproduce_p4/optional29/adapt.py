# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil,sys
def apply(leaf):
 p=leaf/'engram.py'
 src=p.read_text()
 assert 'hy4_flash_engram_residual29' not in src
 src=src.replace('class FlashEngram(nn.Module):','''import os as _env
_ENG29 = _env.getenv('HY4_P_ENGRAM_FUSE29','0') == '1'
if _ENG29:
    from . import hcu_engram

class FlashEngram(nn.Module):''')
 src=src.replace('        gates = []','''        fuse = (_ENG29 and torch.compiler.is_compiling() and self.hc_mult == 4
                and self.hidden_size == 3072 and local.tp_size == 1 and ep_rows is not None
                and hidden.dtype == torch.bfloat16 and hashes.shape[1] == 16)
        gates = []''')
 src=src.replace('            gate = gate * self.hidden_size**-0.5','''            if fuse:
                gates.append(gate)
                continue
            gate = gate * self.hidden_size**-0.5''').replace('        gate = torch.stack(gates, dim=1)','''        if not fuse:
            gate = torch.stack(gates, dim=1)''')
 src=src.replace('        value = value.float()\n        signal = (','''        if fuse:
            inv = (value.float().square().mean(-1, keepdim=True) + eps).rsqrt()
            scales = torch.stack(list(self.unified_per_hc_scales)).float()
            return torch.ops.vllm.hy4_flash_engram_residual29(
                hidden, hashes, *gates, scales, value, self.unified_pre_gamma.float(), inv)
        value = value.float()
        signal = (''')
 assert src.count('if fuse:')==2 and src.count('hy4_flash_engram_residual29')==1
 compile(src,str(p),'exec')
 p.write_text(src)
 shutil.copy2(Path(__file__).with_name('hcu_engram.py'),leaf/'hcu_engram.py')
if __name__=='__main__':apply(Path(sys.argv[1]))
