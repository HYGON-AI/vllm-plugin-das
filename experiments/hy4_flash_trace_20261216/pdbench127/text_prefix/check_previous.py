"""CPU-only deterministic checks. Includes boundary shifts and concurrent clients."""
import concurrent.futures
import random
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from previous import Previous


def main():
    rng=random.Random(123)
    def tokens(s):
        return list(s.encode('utf8'))
    tail=['','4 1 2 3 4 5',' 你好','<special> 7 !']
    seed='0123456 8 9 1 6 2 3 '*12
    variants=[seed[:i]+ext+seed[i:] for i in range(0,len(seed)+1,3) for ext in tail]
    variants.extend([seed[:j] for j in range(0,len(seed),5)])
    variants.extend(['','a'*200,'1 2 3 4 5 6 7 8 9 10 11'])
    rng.shuffle(variants)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        probe=Previous(tokens,pool,block_size=12)
        out,n=probe.batch(seed,allow=True)
        assert n==0
        out.clear()
        out,n=probe.batch(seed+'hi',allow=True)
        assert n>0 and out==tokens(seed+'hi')
        assert probe.batch(seed,allow=False)==(tokens(seed),0)
        probe.clear()
        assert probe.batch(seed,allow=True)[1]==0
        def evaluate(s):
            value,count=probe.batch(s,allow=True)
            assert value==tokens(s) and count<=len(value)
        for v in variants:
            evaluate(v)
        with concurrent.futures.ThreadPoolExecutor(4) as writers:
            list(writers.map(evaluate,variants))
        probe.clear()
        assert not probe._last
    print(2*len(variants),'CPU boundary and concurrency cases passed')


if __name__=='__main__':
    main()
