"""Read-only comparison of roles across different P profiles. No raw prompts."""
import argparse
import csv
import json
from pathlib import Path
import sys


def read(path, physical_cards):
    result=json.loads(path.read_text())
    if result['role'] != 'p' or physical_cards < 1:
        raise ValueError('Expected an independent P run and a positive GPU count')
    declared=(result.get('declared') or {}).get('serve.tp')
    if declared is not None and declared!=physical_cards:
        raise ValueError('Confirmed card count differs from the manifest')
    for x in result['tiers']:
        if len(x['repeat'])<2 or x['mean_output_tokens']!=1 or x['qpm']<=0:
            raise ValueError('Require two repeats of one-token P responses')
        yield dict(profile=result['profile'], cards=physical_cards, concurrency=x['concurrency'],
                   rps=round(x['qpm']/60,5), ttft_ms=round(x['mean_ttft_ms'],3),
                   total_tok_per_s=round(x['total_tpm']/60,2), prefix_hit_pct=round(x['prefix_hit']*100,5),
                   input_per_req=round(x['input_tpm']/x['qpm'],2),
                   uncached_per_req=round(x['uncached_input_tpm']/x['qpm'],2),
                   input_tpm_per_card=round(x['input_tpm']/physical_cards,2),
                   uncached_tpm_per_card=round(x['uncached_input_tpm']/physical_cards,2),
                   submission_grade=result['submission_grade'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cards',required=True,type=int)
    parser.add_argument('files',nargs='+',type=Path)
    args=parser.parse_args()
    rows=[r for file in args.files for r in read(file,args.cards)]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda r:r['concurrency']))
