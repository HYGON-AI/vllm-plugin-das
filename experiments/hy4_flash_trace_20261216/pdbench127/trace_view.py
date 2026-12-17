"""Aggregate diagnostic traces separately from measured customer requests."""
from collections import defaultdict
import csv
import gzip
import json


def sheets(sheet, num, dec, pc):
    prefill = sheet('P分批耗时','单 P 的批次耗时  |  16 卡均值，单位 ms',
        '独立采样，每批有 41 个 MegaMoE、42 个 MLA。按请求数和本次调度 token 数匹配。设备活跃时长为所有流的区间并集，各算子时长可能重叠。未采到前一批时不计算间隔。',
        '分桶|试验|批次|请求数|本批 token|跨度|设备活跃|批内空隙|其中 ≥1 ms|上批间隔|MLA|MQA|MegaMoE|RCCL|iHC 1|iHC 2|复制',
        [10,24,9,10,15,13,13,13,15,13,13,12,14,13,12,12,12],[None,None,num,num,num]+[dec]*12)
    arrival = sheet('P跨卡时差','单 P 的 16 卡通信对齐  |  每次调用的均值，单位 μs',
        '以各卡启动时刻和完成时刻估算。最后一次 CPU 提交之前的部分也包含等待与重叠工作，不能直接折算成加速。图回放次数只统计独立 trace 中 rank 0 的 HIP 调用，不能代表完整压测。',
        '分桶|试验|算子|次数|平均时长|末卡启动前|占比|末卡提交前|最常晚启的卡|晚启次数|结束时差|图回放次数',
        [10,24,20,10,14,15,13,15,19,13,14,16],[None]*3+[num,dec,dec,pc,dec,num,num,dec,num])
    groups = sheet('P算子耗时','单 P 的算子耗时  |  每卡每批，按 16 卡和完整采样批次取均值',
        '限制在主流的完整执行区间。独占时长只计未与其他流重叠的部分，可能包含通信等待。图关联次数只计能用 correlation 匹配到 hipGraphLaunch 的设备事件。批大小见 P分批耗时。',
        '分桶|试验|算子组|采样批数|次/批|μs/次|ms/批|独占 ms/批|占批内时间|最小卡 ms|最大卡 ms|图关联次/批',
        [10,24,32,12,14,15,14,16,16,15,15,18],[None]*3+[num,dec,dec,dec,dec,pc,dec,dec,dec])
    return prefill,arrival,groups


def aggregates(rows):
    groups=defaultdict(list)
    for item in rows:
        groups[item['op']].append(item)
    for op, values in sorted(groups.items()):
        def mean(k):
            if any(v[k]=='' for v in values):
                return None
            return sum(float(v[k]) for v in values)/len(values)
        dur=mean('mean_us')
        before=mean('before_last_start_us')
        if not dur or not 0 <= before <= dur+1e-3:
            raise ValueError('inconsistent collective timing')
        late=defaultdict(int)
        for v in values:
            late[int(v['latest_rank'])]+=1
        latest=max(sorted(late),key=late.get)
        yield [op,len(values),dur,before,before/dur,mean('before_last_cpu_us'),
               latest,late[latest],mean('end_spread_us')]


def add(sheets,row,folder,ids):
    p,a,g=sheets
    steps=folder/'steps.csv'
    if steps.is_file():
        with steps.open() as h:
            for x in csv.DictReader(h):
                if x['source']!=folder.name:
                    raise ValueError('mismatched steps')
                cols=['span','active','idle','gaps1ms','between','MLA','MQA','MegaMoE','RCCL','ihc1','ihc2','copy']
                row(p,[ids[0],ids[2],int(x['step'])+1,int(x['requests']),int(x['tokens'])]+
                    [float(x[k]) if x[k] else None for k in cols])
    skew=folder/'rank_skew.csv'
    if skew.is_file():
        files=list(folder.glob('*_rank0.*.pt.trace.json.gz'))
        count=None
        if len(files)==1:
            with gzip.open(files[0]) as h:
                ev=json.load(h)['traceEvents']
            count=sum(x['name'].startswith('hipGraphLaunch') for x in ev if x.get('cat')=='cuda_runtime')
        with skew.open() as h:
            for series in aggregates(csv.DictReader(h)):
                row(a,[ids[0],ids[2]]+series+[count])

    groups=folder/'p_groups.csv'
    if groups.is_file():
        with (folder/'p_coverage.csv').open() as h:
            cov=list(csv.DictReader(h))
        if len(cov)!=16 or {int(v['rank']) for v in cov}!=set(range(16)):
            raise ValueError('incomplete rank coverage')
        n=int(cov[0]['steps'])
        if not n or any(v['shapes']!=cov[0]['shapes'] or int(v['steps'])!=n for v in cov):
            raise ValueError('inconsistent shapes')
        span=sum(float(v['span_us']) for v in cov)/(16*1000*n)
        solo=sum(float(v['solo_us']) for v in cov)/(16*1000*n)
        with steps.open() as h:
            traced=list(csv.DictReader(h))
        if len(traced)!=n or abs(sum(float(x['span']) for x in traced)/n-span)>0.001:
            raise ValueError('unexpected profile span')
        with groups.open() as h:
            values=list(csv.DictReader(h))
        if abs(sum(float(v['solo_ms_step']) for v in values)-solo)>1e-4:
            raise ValueError('inconsistent kernel accounting')
        for v in values:
            counts=['mean_calls','avg_us','ms_step','solo_ms_step']
            tail=['min_rank_ms','max_rank_ms','graph_correlated_calls']
            row(g,[ids[0],ids[2],v['group'],n]+[float(v[k]) for k in counts]+
                [float(v['solo_ms_step'])/span]+[float(v[k]) for k in tail])
