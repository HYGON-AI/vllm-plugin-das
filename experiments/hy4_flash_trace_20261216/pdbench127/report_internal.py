"""Side-by-side internal numbers. Never write into the customer result."""
import json, math, sys
from pathlib import Path

TARGETS={'hy4-flash-256k': (9100000,410000,110000), 'hy4-flash-1m': (5300000,300000,45000)}


def assess(raw):
    role=raw['role']
    if role not in ('p','d'):
        raise ValueError(role)
    p=role=='p'
    targets=TARGETS[raw['profile']]
    cols=('single_card_input_tpm','single_card_uncached_input_tpm') if p else ('single_card_output_tpm',)
    delay='mean_ttft_ms' if p else 'mean_tpot_ms'
    limits=targets[:2] if p else targets[2:]
    checks={c['id']:c['status'] for c in raw['checks']}
    cards=raw['declared']['serve.tp']
    assert cards==16 and raw['declared']['hardware.gpu_count']==16
    rows=[]
    for x in sorted(raw['tiers'],key=lambda v:v['concurrency']):
        d=x[delay]
        latency_ok=d<7000 if p else d<=25
        tpm=[x.get(y) for y in cols]
        if not all(v is not None and math.isfinite(v) and v>0 for v in tpm) or not math.isfinite(d) or d<=0:
            raise ValueError('Invalid throughput or delay')
        assert len(x['repeat'])>=2
        ratio=[v/l for v,l in zip(tpm,limits)]
        rows.append(dict(tier=x['concurrency'],delay_ms=d,kit_latency=x['verdict'],internal_latency=latency_ok,
            rps=x['qpm']/60,hit=x['prefix_hit'],mtp=x.get('mtp_accept'),values=dict(zip(cols,tpm)),
            target_fraction=dict(zip(cols,ratio)),meets_both=latency_ok and min(ratio)>=1))
    eligible=[]
    for r in rows:
        if not p and not r['internal_latency']: break
        if r['internal_latency']: eligible.append(r)
    selected=max(eligible,key=lambda r:r['values'][cols[0]],default=None) if p else (eligible[-1] if eligible else None)
    failures=[k for k,v in checks.items() if v not in ('PASS','WARN')]
    return dict(role=role,profile=raw['profile'],kit_baseline=raw.get('baseline_metrics'),
        kit_grade=raw['submission_grade'],failed_or_skipped=failures,internal_only=True,
        internal_delay_field=delay,internal_eligible_point=selected,tiers=rows)


if __name__=='__main__':
    print(json.dumps(assess(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
