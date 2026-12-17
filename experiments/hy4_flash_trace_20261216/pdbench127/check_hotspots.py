"""Use small synthetic durations to verify stream and boundary accounting on CPU."""
import random
from collections import Counter
from p_hotspots import charges


def check():
    rng=random.Random(17)
    for case in range(500):
        events=[]
        expected=Counter()
        for _ in range(case%19):
            t=rng.randrange(-5,37)
            events.append((t,t+rng.randrange(1,9),'op',0))
        for t in range(30):
            ids=[i for i,(a,b,*_) in enumerate(events) if a<=t<b]
            expected[ids[0] if len(ids)==1 else ('idle' if not ids else 'shared')]+=1
        solo,idle,shared=charges(0,30,events)
        assert idle==expected.pop('idle',0) and shared==expected.pop('shared',0)
        assert dict(solo)==dict(expected), (case,events,solo,expected)


if __name__=='__main__':
    check()
    print('500 overlap and boundary cases passed')
