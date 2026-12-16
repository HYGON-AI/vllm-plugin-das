"""Distinguish prefix affinity and local DP work from global throughput using kit snapshots."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
import statistics
import sys


def snapshot(path):
    ranks=[collections.Counter() for _ in range(16)]
    for line in path.read_text().splitlines():
        key,_,meta=line.partition('{')
        if not (key.startswith('vllm:') and key.endswith(('_total','_count','_sum'))):
            continue
        rank=re.search(r'\bengine="(\d+)"',meta)
        if not rank:
            continue
        v=float(meta.rsplit('}',1)[1].strip().split()[0])
        ranks[int(rank[1])][key[5:]]+=v
    if not all('prompt_tokens_total' in x for x in ranks):
        raise ValueError(f'Missing DP16 prompt metrics in {path}')
    return ranks


def delta(earlier,later):
    for rank,(a,b) in enumerate(zip(earlier,later)):
        b=b.copy()
        b.subtract(a)
        if any(v<-1e-5 for k,v in b.items() if k.endswith(('_count','_total'))):
            raise ValueError(f'counter reset on rank {rank}')
        yield b


def summarize(name, by_rank, result=None):
    total=sum(by_rank,collections.Counter())
    def ratio(n,d,scale=1):
        return round(total[n]*scale/total[d],6) if total[d] else None
    requests=[int(x['request_success_total']) for x in by_rank]
    row=dict(stage=name,server_requests=sum(requests),engines_with_completions=sum(r>0 for r in requests),
             rank_min=min(requests),rank_max=max(requests),
             rank_cv=round(statistics.pstdev(requests)/statistics.mean(requests),4) if sum(requests) else None,
             engine_counts=' '.join(map(str,requests)),prefix_hit=ratio('prefix_cache_hits_total','prefix_cache_queries_total'),
             kv_compute_per_request=ratio('request_prefill_kv_computed_tokens_sum','request_prefill_kv_computed_tokens_count'),
             server_tpot_ms=ratio('request_time_per_output_token_seconds_sum','request_time_per_output_token_seconds_count',1000),
             server_ttft_ms=ratio('time_to_first_token_seconds_sum','time_to_first_token_seconds_count',1000),
             server_queue_ms=ratio('request_queue_time_seconds_sum','request_queue_time_seconds_count',1000),
             draft_rate=ratio('spec_decode_num_accepted_tokens_total','spec_decode_num_draft_tokens_total'),
             preemptions=int(total['num_preemptions_total']))
    client=result or {}
    for key in ('completed','failed','mean_ttft_ms','mean_tpot_ms','request_throughput','output_throughput'):
        row['client_'+key]=client.get(key)
    if result and result.get('duration') and row['server_requests']:
        row['client_per_card_output_tpm']=round(60*client['total_output_tokens']/16/client['duration'],2)
    else:
        row['client_per_card_output_tpm']=None
    return row


def reports(root):
    def order(p):
        return [int(z) for z in re.findall(r'\d+',p.stem)]
    for path in sorted((root/'server_metrics').glob('*_after.txt'),key=order):
        stage=path.name[:-len('_after.txt')]
        before=path.parent/(stage+'_before.txt')
        data=root/(stage+'.json')
        if not data.is_file():
            continue
        yield summarize(stage,list(delta(snapshot(before),snapshot(path))),json.loads(data.read_text()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    data=list(reports(parser.parse_args().root))
    if not data:
        sys.exit('No completed snapshots')
    writer=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
