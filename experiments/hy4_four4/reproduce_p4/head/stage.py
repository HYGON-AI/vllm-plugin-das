# SPDX-License-Identifier: Apache-2.0
"""Patch a fresh copy only. Input is the prepared plugin root."""
import hashlib
from pathlib import Path
import shutil
import sys


def stage(src, dest):
    base = Path('hcu_vllm_das/models/hy_v4_flash')
    target = base/'model.py'
    old = (src/target).read_bytes()
    if hashlib.sha256(old).hexdigest() != 'a0c04fa2f9e2496a8f8de475cef5922a9e12fc853ac6b81903eb2dc85f84e386':
        raise ValueError('Unknown Flash model')
    text = old.decode()
    for anchor, before in (
        ('class HYV4FlashModel', ''),
        ('from .flash_static import placement_for',
         'from .workspace_head import configure as configure_head\n        self._workspace_head = configure_head(self, vllm_config)\n        '),
        ('return self.norm(self.hc_head(hidden))',
         'if self._workspace_head:\n            from .workspace_head import forward as head_forward\n            return self.norm(head_forward(self.hc_head, hidden))\n        ')):
        if text.count(anchor) != 1:
            raise ValueError(anchor)
        text=text.replace(anchor, before+anchor)
    compile(text, str(target), 'exec')
    if src.resolve() == dest.resolve() or src.resolve() in dest.resolve().parents:
        raise ValueError('Use a separate output path')
    shutil.copytree(src,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (dest/target).write_text(text)
    shutil.copy2(Path(__file__).with_name('workspace_head.py'),dest/base)


if __name__=='__main__':
    stage(*map(Path,sys.argv[1:]))
