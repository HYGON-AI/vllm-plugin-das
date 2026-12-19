"""Guard previously supported row selector outside its original 2..16 envelope.
No attention kernel or score math changes. Never select an unproved new band.
"""
from collections import Counter


def envelope(b, rows):
    if b == 1 and rows in (1408, 6432):
        return 'single:' + str(rows)
    if rows != 8192 or not 17 <= b <= 64:
        return None
    return 'wide:' + ('17-32' if b <= 32 else '33-64')


class Coverage:
    def __init__(self):
        self.checked = Counter()
        self.calls = Counter()
        self.real = Counter()
        self.frozen = False
        self.failed = False
        self.enabled = set()

    def status(self):
        return dict(checked=dict(self.checked), calls=dict(self.calls), real=dict(self.real),
                    frozen=self.frozen, failed=self.failed, enabled=sorted(self.enabled))

    def enable(self):
        assert not self.frozen and not self.failed
        self.enabled = {k for k,v in self.checked.items() if v >= 8}
        self.frozen = True
        return self.status()

    def select(self, b,n,base,fast,dest):
        scope = envelope(b,n)
        if scope is None:
            return base(dest)
        if self.frozen:
            if scope not in self.enabled:
                return base(dest)
            self.calls[scope] += 1
            return fast(dest,None)
        ref=base(dest)
        if self.checked[scope] >= 16:
            return ref
        import torch
        assert ref.shape == (n,2051) and ref.dtype == torch.int32
        alt=torch.full_like(ref, -2147483648)
        rec=Counter()
        result=fast(alt,rec)
        if (rec['mqa_rows'] != n or rec['top_rows'] != n or not torch.equal(ref,result)):
            self.failed=True
            raise RuntimeError(('index extension differs from native',scope,b,n,dict(rec)))
        self.real['N'+str(b)+':'+str(n)] += 1
        self.checked[scope] += 1
        return ref

    def enable_default(self):
        self.enabled = {envelope(b, n) for b in (1, 17, 33)
                        for n in (1408, 6432, 8192) if envelope(b, n)}
        self.frozen = True
        return self.status()
