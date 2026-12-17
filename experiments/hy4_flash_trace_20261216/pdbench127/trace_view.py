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
    return prefill,arrival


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
    p,a=sheets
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
