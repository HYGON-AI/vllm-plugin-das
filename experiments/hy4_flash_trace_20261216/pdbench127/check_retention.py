"""Replay the installed SWA reachability and lookup functions with an unbounded CPU pool."""
from pathlib import Path
import itertools
import json
import torch
torch.cuda._lazy_init=lambda *a,**k: (_ for _ in ()).throw(AssertionError("No device initialization"))
from transformers import AutoTokenizer
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager as Manager
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.config.cache import CacheConfig


class Pool:
    hash_block_size=256
    null_block=None
    def __init__(self):
        self.positions=set()

    def get_cached_block(self, hashed, groups):
        assert groups==[0]
        return (hashed,) if hashed in self.positions else None


def simulate(shared,total,interval):
    block=256
    spec=SlidingWindowMLASpec(block_size=block,num_kv_heads=1,head_size=576,
            dtype=torch.uint8,cache_dtype_str='fp8_ds_mla',sliding_window=512)
    pool=Pool()
    hashes=list(range(total//block))
    def save(start, extra):
        reach=(*replay_boundaries(total,block,False),*extra)
        mask=Manager.reachable_block_mask(start,len(hashes),block,spec,False,interval,reach)
        for i in range(start,len(hashes)):
            if mask is None or mask[i-start]:
                pool.positions.add(i)
    def lookup(limit):
        return Manager.find_longest_cache_hit(hashes,limit,[0],pool,spec,False,block)[1]
    save(0,())
    second=lookup(shared)
    same=lookup(total-1)
    # Simulate discovery of the uncached common prefix by a full-attention group.
    boundary=shared//block*block
    if second<boundary:
        save(second//block,(boundary,))
    third=lookup(shared)
    assert third==boundary and same==(total-1)//block*block
    assert second==(boundary//interval*interval if interval else 0)
    return dict(checkpoint_interval=interval,replay_hit=same,first_sibling_hit=second,
                next_sibling_hit=third,retained_blocks=len(pool.positions))


def main():
    assert CacheConfig().prefix_cache_retention_interval==0
    tok=AutoTokenizer.from_pretrained('ref_tokenizer',local_files_only=True)
    for bucket in ('256k','1m'):
        f,=(Path('prep')/bucket/'datasets').glob('*replay*.jsonl')
        with f.open() as file:
            prompts=[json.loads(row)['prompt'] for row in itertools.islice(file,0,33,16)]
        ids=[tok.apply_chat_template([dict(role='user',content=[dict(type='text',text=s)])],
             tokenize=True,return_dict=False,add_generation_prompt=True) for s in prompts]
        shared=sum(1 for _ in itertools.takewhile(lambda x:len(set(x))==1,zip(*ids)))
        for interval in (0,8192,16384):
            result=simulate(shared,len(ids[0]),interval)
            print(json.dumps(dict(bucket=bucket,lengths=list(map(len,ids)),shared=shared,**result)))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':
    main()
