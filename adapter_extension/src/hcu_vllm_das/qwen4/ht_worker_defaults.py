"""Default-on worker lifecycle hooks for the W4A8/HT fast paths."""
from __future__ import annotations

import functools
import os
import traceback


def _enable_after_load(worker):
    if os.environ.get('DAS_QWEN4_HT_GDN_WIDE') != '1':
        return
    try:
        from . import ct_ht_mtp_cache as mtp

        info = mtp.policy(worker, 'check')
        if info.get('mode') == 'unsupported':
            return
        mtp.policy(worker, 'start')
        worker._w4_kvonly.mode = 'live'
        worker._w4_kvonly.pad_ok = 8
    except Exception:
        traceback.print_exc()
        return

    try:
        from . import ct_ht_idle_vote as idle

        info = mtp.policy(worker, 'status')
        idle.extend(worker, 'check', info)
        idle.extend(worker, 'start', info)
        worker._ht_idle_vote.live = True
        tails = worker._ht_tails
        for h in tails:
            if not h.armed:
                h.arm()
            h.live = True
        joint = getattr(worker, '_ht_joint_idle', None)
        if joint is not None:
            joint.live = True
    except Exception:
        traceback.print_exc()


def install_worker_defaults():
    from vllm.v1.worker.gpu_worker import Worker

    original = Worker.load_model
    if getattr(original, '_das_ht_after_load', False):
        return

    @functools.wraps(original)
    def load_model(self, *args, **kwargs):
        original(self, *args, **kwargs)
        _enable_after_load(self)

    load_model._das_ht_after_load = True
    Worker.load_model = load_model
