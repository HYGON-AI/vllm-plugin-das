# SPDX-License-Identifier: Apache-2.0
"""Scoped numerical and timing check for the large-row routed intermediate.

Intended for real-model checks on a separate suffix cohort.  No timing or
synchronization is used by the selected path. Do not use micro timings for
an end-to-end throughput claim. No monkey-patching or changes to AITER.
"""
import os
import statistics
import torch
from .ct_ht_valid_silu import fused_local


class LocalActivationCheck:
    def __init__(self):
        self.state = 'off'
        self.warps = 0
        self.samples = []
        self.active = 0
        self.failure = ''

    def policy(self, tag):
        if tag == 'check':
            if self.state != 'off' or self.samples:
                raise RuntimeError('only one verification window per service')
            self.state = 'check'
        elif tag == 'freeze':
            if self.state not in ('check', 'rejected'):
                raise RuntimeError('verification window not active')
            self.state = 'ready' if not self.failure else 'rejected'
        elif tag in ('1','2','4'):
            if self.state != 'ready' or tag not in self.eligible():
                raise RuntimeError('unqualified EP intermediate')
            self.warps = int(tag)
            self.state = 'active'
        elif tag == 'native':
            self.warps = 0
            self.state = 'native'
        elif tag != 'status':
            raise ValueError(tag)
        return dict(state=self.state, warps=self.warps, checks=len(self.samples),
                    active=self.active, error=self.failure, eligible=self.eligible(),
                    samples=self.samples if tag == 'freeze' else [])

    def eligible(self):
        if self.failure or len(self.samples) < 8:
            return {}
        # Include large IPC receives.  A shape and numerical comparison on
        # merely small sender batches does not qualify this kernel.
        if sum(x['rows'] >= 12000 for x in self.samples) < 4:
            return {}
        result = {}
        for k in ('1','2','4'):
            if not all(x['exact'][k] for x in self.samples):
                continue
            ratios = [x['timings'][k] / x['timings']['native'] for x in self.samples]
            if statistics.median(ratios) < 0.95:
                result[k] = statistics.median(ratios)
        return result

    @staticmethod
    def _ms(fn):
        fn()
        begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(3):
            fn()
        end.record(); end.synchronize()
        return begin.elapsed_time(end) / 3

    def should_check(self, n):
        if self.state!='check' or not 6104 <= n <= 16384:
            return False
        # Do not exhaust the check on the first small, single-sided prompt.
        bucket = n >= 12000
        return sum((x['rows']>=12000)==bucket for x in self.samples) < (10 if bucket else 2)

    def validate(self, x, ids, reference, native):
        if not self.should_check(len(ids)):
            return
        # This is executed only while the reference provider owns output.
        # A failed comparison keeps the serving path on the reference.
        try:
            if not torch.cuda.get_device_properties(x.device).gcnArchName.startswith('gfx936'):
                raise ValueError('unsupported device')
            good = ((ids >= 0) & (ids < 128)).reshape(-1,1)
            valid = int(good.sum().item())
            if valid == 0 or valid >= good.numel():
                return
            q0,s0=reference
            out=torch.empty_like(q0); sc=torch.empty_like(s0)
            timings={};exact={}; options=['native','1','2','4']; offset=len(self.samples)%4
            for name in options[offset:]+options[:offset]:
                if name == 'native':
                    timings[name]=self._ms(native)
                    continue
                def run():
                    return fused_local(x,ids,warps=int(name),outputs=(out,sc))
                out.fill_(-128); sc.fill_(-1.0);run()
                # Inactive rows must stay untouched; a negative scale also
                # catches a failure to write an active all-zero row.
                exact[name]=(torch.equal(out,torch.where(good,q0,-128)) and
                             torch.equal(sc,torch.where(good,s0,-1.0)))
                timings[name]=self._ms(run)
            if min(timings.values()) <= 0:
                raise RuntimeError('invalid device events')
            self.samples.append(dict(rows=len(ids),valid=valid,exact=exact,timings=timings))
        except Exception as exc:
            self.failure=repr(exc)[:380];self.state='rejected'
            print('HT_GLU_REJECTED',self.failure,flush=True)

    def validate_output(self, sample_index, reference, invoke):
        # The caller still returns the existing native provider's output.
        # Test the entire local fused path, including skipped zero-init, both
        # Marlin calls and the masked weighted reduction on model activations.
        if self.state != 'check' or len(self.samples) != sample_index + 1:
            return
        record=self.samples[sample_index]
        saved=self.warps, self.active
        try:
            check={}
            candidate=torch.empty_like(reference)
            for tag in ('1','2','4'):
                self.warps=int(tag)
                candidate.fill_(float('nan'))
                invoke(candidate)
                check[tag] = torch.equal(reference.view(torch.int16), candidate.view(torch.int16))
                record['exact'][tag] = record['exact'][tag] and check[tag]
            record['final_bf16_bits']=check
        except Exception as exc:
            self.failure=repr(exc)[:380]; self.state='rejected'
            print('HT_GLU_FINAL_REJECTED',self.failure,flush=True)
        finally:
            self.warps,self.active=saved

    def apply(self, x, ids):
        self.active += 1
        return fused_local(x, ids, warps=self.warps)


activation=LocalActivationCheck()
