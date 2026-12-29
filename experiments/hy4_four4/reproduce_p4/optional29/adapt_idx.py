# SPDX-License-Identifier: Apache-2.0
"""Patch a new copy of the plugin. Opt-in only on the PCP DeepGEMM path."""
from pathlib import Path
import shutil
import sys

def apply(leaf):
    p = leaf / 'compressed_indexer.py'
    src = p.read_text()
    target = '            output[:tokens].copy_(expand_groups(selected, logical, self.ratio, active=live))'
    if src.count(target) != 1 or 'HY4_P_EXPAND29' in src or 'import os' not in src:
        raise RuntimeError("Unsupported or previously patched compressed_indexer")
    src = src.replace(target, '''            if (os.getenv("HY4_P_EXPAND29") == "1" and self.ratio == 4
                    and selected.shape == (tokens, 511) and selected.stride(1) == 1
                    and selected.dtype in (torch.int32, torch.int64)
                    and live is not None and live.dtype == torch.bool
                    and live.shape == logical.shape == (tokens,)
                    and logical.dtype in (torch.int32, torch.int64)
                    and output.shape[1:] == (2048,) and output.stride(1) == 1
                    and output.dtype == torch.int32 and output.stride(0) >= 2048
                    and output.is_cuda and self.max_model_len <= 327680):
                from .expand29 import expand_into
                expand_into(selected, logical, live, output[:tokens])
                if tokens >= 8192 and not getattr(self, "_expand29_logged", False):
                    print(f"HY4 IndexPool compact pid={os.getpid()} rows={tokens}", flush=True)
                    self._expand29_logged = True
            else:
    ''' + target)
    compile(src,str(p),'exec')
    shutil.copy2(Path(__file__).with_name('expand29.py'), leaf/'expand29.py')
    p.write_text(src)

if __name__ == '__main__':
    apply(Path(sys.argv[1]))
