"""Separate extended runs from customer scores, and bind them to the same instance."""
import csv
import hashlib
import json
import math
import statistics

from extend_p import PLANS

GOALS={'1m':(5300000,300000),'256k':(9100000,410000)}


def points(path):
    ext=json.loads(path.read_bytes())
    ref=path.with_name('result.json').read_bytes()
    base=json.loads(ref)
    assert ext['source']=='exploratory_extension' and not ext['submission_grade']
    assert ext['role']==base['role']=='p' and ext['case']+'_p'==path.parent.name
    assert ext['physical_cards']==base['baseline_metrics']['card_count']==16
    assert ext['original_sha256']==hashlib.sha256(ref).hexdigest()
    bucket=ext['bucket']
    assert base['profile']=='hy4-flash-'+bucket
    high=ext['tiers']
    assert [x['concurrency'] for x in high]==list(PLANS[bucket][:len(high)])
    assert [x['concurrency'] for x in base['tiers']]==list(range(1,9))
    with path.with_name('extended_latency.csv').open() as f:
        latency={r['tier']:r for r in csv.DictReader(f)}
    best=max(x['qpm'] for x in base['tiers'] if x['mean_ttft_ms']<7000)
    for pt in high:
        c=pt['concurrency']
        repeats=[m for m in ext['measurements'] if m['concurrency']==c]
        assert [m['rep'] for m in repeats]==[1,2] and pt['runs']==2
        assert len({r['dataset_sha256'] for r in repeats})==2
        for key in ['qpm','mean_ttft_ms','single_card_input_tpm','single_card_uncached_input_tpm']:
            assert math.isclose(pt[key],statistics.mean(r[key] for r in repeats))
        rs=[latency[f'c{c}_r{i}'] for i in (1,2)]
        for r,measurement in zip(rs,repeats):
            assert int(r['completed'])==measurement['completed']==10*c and int(r['failed'])==0
            assert abs(float(r['prefix_hit'])-measurement['prefix_hit'])<1e-6
            assert abs(float(r['rps'])-measurement['qpm']/60)<1e-4
            assert int(r['preemptions'])==measurement['preemptions']
            assert measurement['mean_output_tokens']==1 and measurement['_warmups']==10
        yield pt,rs,best,GOALS[bucket]


def add(root,identifiers,sheet,row,num,dec,pc,hit):
    ws=sheet('P 扩展并发','单 P 高并发摸底  |  独立于客户工具的 1–8 档计分',
        '沿用客户工具的请求与统计函数。每轮 10 条预热，正式测量 10 × 并发，共两轮。RPS 变化相对于同一服务标准档中 TTFT 达标的最高 RPS。排队、预填、抢占为含预热的服务端计数。每档平均延迟和两轮分别是否达标单列。',
        '分桶|试验|并发|总成功|RPS|变化|TTFT ms|均值 <7s|两轮均 <7s|命中率|输入 TPM/卡|达成比例|未命中 TPM/卡|达成比例|排队 ms|预填 ms|抢占|两轮 RPS|两轮 TTFT ms|命中范围',
        [10,29,9,12,12,12,14,13,15,15,17,13,19,13,14,14,9,22,25,14],
        [None,None,num,num,dec,pc,dec,None,None,hit,num,pc,num,pc,dec,dec,num,None,None,None])
    details=sheet('P 扩展逐轮','高并发单 P  |  每轮延迟分布与服务端计数',
        '首 token 间隔取相邻两次返回首 token 的最长时间。主线程等待上界取该间隔前后最近的两个采样点，含采样边界。未覆盖全部线程时留空。缓存列只记录该间隔内写入的 Triton 编译元数据文件，无法排除其他类型的编译。',
        '分桶|试验|轮次|成功|RPS|平均 ms|中位数 ms|P99 ms|≥7s 条数|最长间隔 ms|排队 ms|预填 ms|命中率|抢占|主线程等待上界 ms|间隔内缓存写入',
        [10,29,14,10,11,14,15,14,12,17,14,14,14,10,23,38],
        [None,None,None,num,dec,dec,dec,dec,num,dec,dec,dec,hit,num,dec,None])
    for path in sorted(root.glob('*/extended.json')):
        bucket,role,tag=identifiers[path.parent.name]
        tails={}
        if path.with_name('extended_tail.csv').is_file():
            with path.with_name('extended_tail.csv').open() as stream:
                tails={r['tier']:r for r in csv.DictReader(stream)}
        for point,rs,best,goals in points(path):
            for r in rs:
                tail=tails.get(r['tier'])
                if not tail:
                    continue
                assert int(tail['completed'])==int(r['completed'])
                wait=float(tail['max_runqueue_bound_ms']) if int(tail['sampled_threads'])==17 else None
                row(details,[bucket,tag,r['tier'],int(r['completed']),float(r['rps']),float(r['client_ttft_ms']),
                        float(tail['median_ms']),float(tail['p99_ms']),int(tail['over_7s']),float(tail['max_interval_ms']),
                        float(r['queue_ms']),float(r['prefill_ms']),float(r['prefix_hit']),int(r['preemptions']),
                        wait,tail['cache_records'] or '未观察到'])
            def delay(k):
                ns=sum(int(r['n_server']) for r in rs)
                return sum(float(r[k])*int(r['n_server']) for r in rs)/ns
            def status(key):
                return '通过' if point[key] else '未通过'
            inputs=point['single_card_input_tpm']
            misses=point['single_card_uncached_input_tpm']
            row(ws,[bucket,tag,point['concurrency'],sum(int(r['completed']) for r in rs),
                    point['qpm']/60,point['qpm']/best-1,point['mean_ttft_ms'],
                    status('mean_below_7s'),status('both_below_7s'),point['prefix_hit'],
                    inputs,inputs/goals[0],misses,misses/goals[1],delay('queue_ms'),delay('prefill_ms'),
                    sum(int(r['preemptions']) for r in rs),' / '.join(r['rps'] for r in rs),
                    ' / '.join(r['client_ttft_ms'] for r in rs),status('hit_in_profile')],(8,9,20))
