"""CPU experiment for a single, isolated synthetic benchmark renderer.

Reuse deterministic, independent tokenizer work from the immediately previous
request. No model KV, sampling, client or dataset changes. Never enable this
in a shared API server. The instance retains plaintext until clear() or exit.
"""
from threading import Lock

from parallel_encode import pieces


class Previous:
    def __init__(self, ids, pool, *, block_size=16384):
        self._ids=ids
        self._pool=pool
        self._size=block_size
        self._lock=Lock()
        self.clear()

    def clear(self):
        with self._lock:
            self._last=()

    def batch(self, text, *, allow):
        """Caller must separately verify tokenizer hash, flags and cache scope."""
        if type(text) is not str:
            raise TypeError('text must be a string')
        blocks=list(pieces(text,self._size))
        can_keep=allow and len(text)<=1048576 and len(blocks)>1
        with self._lock:
            snapshot=self._last if can_keep else ()
        # An intervening request, different offsets or a change in a piece
        # always creates a miss. The final, potentially partial block is live.
        common=0
        result=[]
        for idx,(old,tokens) in enumerate(snapshot):
            if idx>=len(blocks)-1 or old!=blocks[idx]:
                break
            common+=1
            result.extend(tokens)
        reused=len(result)
        candidate=list(snapshot[:common])
        for idx,ids in enumerate(self._pool.map(self._ids,blocks[common:]),common):
            result.extend(ids)
            if can_keep and idx<len(blocks)-1 and len(result)<=393216:
                candidate.append((blocks[idx],tuple(ids)))
        if allow:
            with self._lock:
                self._last=tuple(candidate) if can_keep else ()
        return result,reused
