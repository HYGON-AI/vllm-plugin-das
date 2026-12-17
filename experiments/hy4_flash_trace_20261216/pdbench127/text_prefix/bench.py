"""Offline in-memory diagnostic. Only run on the two kit-generated text datasets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import itertools
import json
import os
import statistics as st
import time

from parallel_encode import pieces,validate
from previous import Previous


def main():
    if os.getenv('ROCR_VISIBLE_DEVICES')!='' or os.getenv('TOKENIZERS_PARALLELISM')!='false':
        raise ValueError('Use an isolated CPU process')
    from tokenizers import Tokenizer
    path=Path('ref_tokenizer/tokenizer.json')
    validate(path)
    tok=Tokenizer.from_file(str(path))

    def ids(s):
        return tok.encode_batch_fast([s],add_special_tokens=False)[0].ids

    def check(bucket,pool):
        def baseline(text):
            out=[]
            for ids_ in pool.map(ids,pieces(text,16384)):
                out.extend(ids_)
            return out

        duration={'parallel':[],'reuse':[]}
        ratios=[]
        n=0
        blocks=Previous(ids,pool)
        for suffix in ['_c1.jsonl','_c8_r2.jsonl']:
            path,=(Path('prep')/bucket/'datasets').glob('*'+suffix)
            with path.open() as f:
                for line in itertools.islice(f,8):
                    text=json.loads(line)['prompt']
                    expected=tok.encode(text,add_special_tokens=False).ids
                    for kind in (['parallel','reuse'] if n%2==0 else ['reuse','parallel']):
                        start=time.perf_counter()
                        if kind=='reuse':
                            result,hit=blocks.batch(text,allow=True)
                            ratios.append(hit/len(expected))
                        else:
                            result=baseline(text)
                        duration[kind].append((time.perf_counter()-start)*1000)
                        assert result==expected
                    n+=1
        assert n==16 and ratios[0]==0.
        blocks.clear()
        print(json.dumps(dict(bucket=bucket,matched=n,threads=8,
            parallel_ms=round(st.median(duration['parallel'][1:]),3),
            reuse_ms=round(st.median(duration['reuse'][1:]),3),
            first_ms=round(duration['reuse'][0],3),
            reusable_id_fraction=round(st.mean(ratios[1:]),6))),flush=True)

    with ThreadPoolExecutor(8) as pool:
        for b in ('256k','1m'):
            check(b,pool)


if __name__=='__main__':
    main()
