"""Attach P16 profiling evidence to the device workbook, separate from kit results."""
import csv
from collections import defaultdict
from statistics import mean
import json

from comm_report import sheet, SITES


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def obj(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capture(live, folder, native):
    analysis = live / 'analysis' / folder.name
    prefix = rows(analysis / 'prefix.csv')
    samples = rows(analysis / 'samples.csv')
    coverage = rows(folder / 'p_coverage.csv')
    totals = rows(folder / 'p_groups.csv')
    jit = rows(folder / 'jit_windows.csv')
    traces = rows(analysis / 'files.csv')
    n = len(samples)
    ranks = set(range(16))
    require(len(traces)==16 and len({r['file'] for r in traces})==16,'trace inventory')
    require(n == obj(analysis / 'contexts.json')['active'] and n>=1,'active steps')
    require(len(coverage)==16 and {int(x['rank']) for x in coverage}==ranks
            and all(int(x['steps'])==n for x in coverage), '16 ranks')
    require(len(jit)==16 and {x['tier'] for x in jit}==
            {f'c{c}_r{r}' for c in range(1,9) for r in (1,2)}, 'timed windows')
    if native:
        for key in ('deepgemm_mqa_active','deepgemm_mqa_trace','index_pages_active'):
            require(obj(folder / (key+'.json'))['verified'],key)
        require(n>=5,'insufficient active steps')
    version=folder.name.split('_')[1]
    bucket=folder.name.split('_')[2].upper()
    label=[bucket,version]
    steps=[]
    backend='deepgemm' if native else 'aiter'
    other='aiter' if native else 'deepgemm'
    for i, sample in enumerate(samples):
        portion=[r for r in prefix if int(r['step'])==i]
        require(int(sample['step'])==i and len(portion)==16 and
                {int(x['rank']) for x in portion}==ranks, 'step/ranks')
        require(all(float(x[backend])>0 and float(x[other])==0 and
                    (x['req'],x['tokens'])==(sample['req'],sample['tokens'])
                    for x in portion), 'unmatched backend or shape')
        def avg(k):
            return mean(float(x[k]) for x in portion)
        steps.append(label+[i,int(sample['req']),int(sample['tokens']),float(sample['calls']),
                            avg(backend),float(sample['top512']),avg('span'),avg('prefix_ms'),
                            avg('prefix_gap_ms'),avg('dtoh_count'),avg('dtoh_api_ms'),
                            max(float(x['span']) for x in portion)])
    require(len(prefix)==16*n,'unexpected per-rank rows')
    summary=[]
    for r in totals:
        require(int(r['n_steps'])==n,'wrong coverage')
        summary.append(label+[n,r['group']]+[float(r[k]) for k in
                  ('mean_calls','avg_us','ms_step','solo_ms_step','min_rank_ms','max_rank_ms')])
    comm=[]
    if native:
        path=folder / 'index_step_comm' / 'aligned.csv'
        if not path.exists():
            path=analysis / 'comm' / 'aligned.csv'
    else:
        path=folder / 'comm' / 'aligned.csv'
    if path.exists():
        operations=rows(path)
        expected={'Engram ID':1,'Engram rows':1,'Index keys':12,'Index positions':1 if native else 12,
                  'KV latent':42,'K RoPE':42,'Hidden':1}
        for i,s in enumerate(samples):
            site_rows=defaultdict(list)
            for op in operations:
                if int(op['step'])==i:
                    site_rows[op['site']].append(op)
            require({k:len(v) for k,v in site_rows.items()}==expected,'wrong collective layout')
            for name,items in site_rows.items():
                def total(k):
                    return sum(float(x[k]) for x in items)
                comm.append(label+[i,int(s['req']),int(s['tokens']),SITES[name],len(items),
                                   total('mean_ms'),total('pre_api_ms'),total('common_ms'),
                                   total('rank0_ms')])
    else:
        require(not native,'missing communication evidence')
    jit_rows=[label+[x['tier'],int(x['ttir_in_timer']),x['names'],float(x['first10_ms']),
                     float(x['last70_ms'])] for x in jit]
    return steps, summary, comm, jit_rows


def render(wb,live,history,controls,buckets):
    groups=[[],[],[],[]]
    for bucket in buckets:
        for folder,native in [(history/controls[bucket][0],False),(live/('fix_p4jmap_'+bucket),True)]:
            for dst,src in zip(groups,capture(live,folder,native)):
                dst.extend(src)
    sheet(wb,'打分逐步',[10,16,8,10,12,11,13,13,14,14,14,12,13,14],
          '16 卡真实请求 · IndexPool 各层汇总到每步  |  独立采样，耗时单位 ms',
          '按卡取均值。打分到选取的跨度包含其中的 TopK 等操作。前段含同流其他工作。不同步的 token 数、请求数及页布局会变，不跨形状推算整机加速。旧版 256K 仅有 4 个有效步。',
          ['桶','版本','步','请求数','总 token','打分次数','打分核','Top512','打分至选取','打分前段','前段间隙','D2H 次数','D2H API','最慢卡打分\n至选取'],groups[0])
    sheet(wb,'算子分布',[10,15,10,32,13,14,16,15,14,14],
          '单 P 设备算子 · 每卡每步平均  |  仅含 execute_context 窗口内的设备事件',
          '同一版本内按累计耗时排列。独占时长排除其他设备事件重叠，仍含等待。MQA 组可能含调度辅助核，打分核单看打分逐步。各组不能独立折算成整机收益。',
          ['桶','版本','有效步','算子组','次数 / 步','均次 μs','累计 ms','独占 ms','最小卡 ms','最大卡 ms'],groups[1])
    sheet(wb,'通信逐步',[10,15,8,10,12,24,9,15,17,16,15],
          '16 卡通信 · 按发起位置分组，单位 ms  |  包含最后一次隐藏状态收集',
          '设备核与 nccl 标注只计一次。末卡提交前的部分可能已经在传输。交集为 16 卡同时处于核内的时间。旧版 256K 未满 5 步，未纳入通信核验。',
          ['桶','版本','步','请求数','总 token','位置','次数','16 卡均时','末卡提交前','16 卡交集','rank 0 累计'],groups[2])
    sheet(wb,'编译核对',[11,16,12,15,55,15,15],
          '计时窗口内新增 Triton TTIR 文件  |  未删除波动请求',
          '检查以时间戳与各轮计时区间重叠为准。0 仅表示未观察到新增该类文件。首 10 条和后 70 条都来自同一轮正式请求，单位 ms。',
          ['桶','版本','轮次','新增个数','对应文件','前 10 TTFT','后 70 TTFT'],groups[3])
