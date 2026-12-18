"""Read-only C9 analysis. Keep 80 measured requests distinct from 90 service samples."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
import sys

from openpyxl import Workbook, load_workbook
from comm_report import sheet
from stability import review


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def hist(path):
    result = {}
    for line in path.read_text().splitlines():
        m = re.match(r'^vllm:iteration_tokens_total_(sum|count|bucket)\{([^}]*)\}\s+(\S+)', line)
        if not m:
            continue
        key = float(re.search(r'le="([^"]+)"',m[2])[1]) if m[1]=='bucket' else m[1]
        value = float(m[3])
        check(key not in result and value.is_integer() and 'engine="0"' in m[2],
              f'{path}: expected one integer-valued P engine')
        result[key] = int(value)
    return result


def histogram(folder, tag):
    a, b = [hist(folder/(tag+'_'+x+'.txt')) for x in ('before','after')]
    check(set(a)==set(b), 'metrics schema changed')
    d = {k:b[k]-v for k,v in a.items()}
    bins = [d[4096], d[8192]-d[4096], d[16384]-d[8192], d['count']-d[16384]]
    cumulative = [d[k] for k in sorted(k for k in d if isinstance(k, float))]
    check(d['count']==d[float('inf')] and cumulative==sorted(cumulative) and min(d.values())>=0,
          'counter reset or broken iteration histogram')
    return [d['sum'], d['count'], *bins]


def workers(path):
    captures = defaultdict(list)
    for row in rows(path):
        m = re.fullmatch(r'VLLM::Worker_PCP(\d+)_EP(\d+)', row['name'])
        if m:
            check(m[1]==m[2], 'unexpected PCP/EP mapping')
            captures[int(m[1])].append((int(row['mono_ns'])/1e9, int(row['runtime_ns']),
                 int(row['rq_wait_ns']), int(row['cpu']), int(row['pid'])))
    check(set(captures)==set(range(16)), 'incomplete CPU logs')
    return captures


def host_stats(captures, starts, ttfts):
    lo, hi = min(starts), max(x+y for x,y in zip(starts,ttfts))
    runs, waits, switches, coverage = [], [], 0, []
    for samples in captures.values():
        sub = [r for r in samples if lo<=r[0]<=hi]
        check(len(sub)>=2 and len({r[-1] for r in sub})==1, 'insufficient per-worker coverage')
        first, last = sub[0], sub[-1]
        seconds = last[0]-first[0]
        check(seconds>0 and first[1]<=last[1] and first[2]<=last[2], 'scheduler counter reset')
        coverage.append(seconds/(hi-lo))
        runs.append((last[1]-first[1])/(seconds*1e9))
        waits.append((last[2]-first[2])/(seconds*1e9))
        switches += sum(x[3]!=y[3] for x,y in zip(sub,sub[1:]))
    return [100*mean(runs), 100*max(waits), switches, 100*min(coverage)]


def collect(path):
    verified = review(path)
    bucket = path.name.split('_')[-1]
    pre = path/'preheat/review.json'
    warm = '无独立记录'
    if pre.exists():
        obj = json.loads(pre.read_bytes())
        warm = '满足预热检查' if obj['all_warm'] else '有未稳定档'
    src = path/'p_only'
    cap = workers(path/(bucket+'.host.csv'))
    windows = list(rows(path/'jit_windows.csv'))
    jit = {r['tier']:r for r in windows}
    check(len(windows)==len(jit)==16, 'missing or duplicate JIT windows')
    service = {r['tier']:r for r in rows(path/'latency.csv')}
    compact, details, order = [], [], []
    for item in verified:
        c = item['c']
        pair = []
        for i in (1,2):
            tag = f'c{c}_r{i}'
            raw = json.loads((src/(tag+'.json')).read_bytes())
            st, tt = raw['start_times'], raw['ttfts']
            check(len(st)==len(tt)==raw['completed']==80 and raw['failed']==0 and
                  raw['max_concurrency']==c and raw['total_output_tokens']==80 and
                  abs(mean(tt)*1000-item[f'client_ttft_ms_r{i}'])<.006, 'unmatched client')
            svc = service[tag]
            segments = histogram(src/'server_metrics', tag)
            check(jit[tag]['case']==path.name, 'unmatched JIT report')
            key = [path.name,c,i]
            stats = host_stats(cap,st,tt)
            timing = [float(svc[k]) for k in ('client_ttft_ms','rps','server_ttft_ms','queue_ms',
                                               'prefill_ms','residual_ms','prefix_hit')]
            check(all(t>0 for t in tt) and 0<=timing[-1]<=1
                  and abs(sum(timing[3:6])-timing[2])<.02, 'invalid duration or prefix hit')
            builds = int(jit[tag]['ttir_in_timer'])
            pair.append((timing,segments,stats,builds))
            details.append(key+timing+segments+stats+[builds,int(svc['preemptions'])])
            if c==1:
                check(st==sorted(st), 'C1 order')
                order.append([path.name,i,mean(tt)*1000, *[mean(tt[k:k+10])*1000 for k in range(0,80,10)]])
        slow = int(pair[1][0][0]>pair[0][0][0])
        a,b = pair[slow],pair[1-slow]
        compact.append([path.name,c,warm,item['status'],item['mean_ttft_ms_spread'],item['qpm_spread'],
                        slow+1, *[a[0][k]-b[0][k] for k in [0,2,3,4,5]], a[1][0]-b[1][0],
                        a[1][1]-b[1][1],max(a[2][1],b[2][1]),a[3]+b[3]])
    return compact, details, order


def main(archive, out):
    pairs, details, order = [], [], []
    for p in sorted(archive.glob('fix_p4*')):
        if (p/'result.json').exists():
            a,b,c=collect(p)
            pairs.extend(a)
            details.extend(b)
            order.extend(c)
    check(pairs, 'no recordings')
    wb = Workbook()
    wb.remove(wb.active)
    pairs.sort(key=lambda x: -max(x[4], x[5]))
    sheet(wb,'重复对照',[25,9,18,12,16,15,12,15,15,13,14,14,15,12,15,11],
          'HY4-Flash 单 P  ·  C9 重复性与时延差',
          '同一服务、同一并发两轮，时延单位 ms。差值为客户端平均 TTFT 较慢轮减较快轮。服务窗口有 90 个样本，含额外请求，不能与客户端 80 条直接相减。C9 取 TTFT 和 QPM 中较大的相对差。',
          ['实验','并发','独立预热','本档 C9','TTFT 离散占比','QPM 离散占比','较慢轮','客户端 TTFT 差','服务 TTFT 差','排队差','Prefill 差','其余差','调度 token 差','调度步差','CPU 最大等待 %','新 TTIR'],pairs)
    sheet(wb,'逐轮',[25,9,8,14,11,14,11,13,13,14,15,13,13,15,15,14,12,13,12,13,12,10],
          '客户端、服务端与 worker 时间窗口',
          '客户端 TTFT 与 RPS 取 80 条，服务端取 90 条。步数分布按 vLLM 迭代 token 直方图求差。CPU 按客户端窗口内的主线程样本统计，运行时间含忙等，排队是各卡最大占比。TTIR 只反映新编译文件。',
          ['实验','并发','轮','客户端 TTFT','RPS','服务 TTFT','排队','Prefill','服务其余','前缀命中占比','调度 token','调度步','≤4096','4097–8192','8193–16384','>16384','运行均值 %','CPU 排队 %','采样换核','覆盖下限 %','新 TTIR','抢占'],details)
    sheet(wb,'C1 时序',[25,9,14]+[13]*8,'单并发 · 客户端首 token 时延分段均值',
          '按请求开始顺序每 10 条一组，单位 ms。包括全部 80 条正式请求。观察持续偏移或偶发慢请求，不重算客户分数。',
          ['实验','轮','全轮 TTFT']+[f'{i+1}–{i+10}' for i in range(0,80,10)],order)
    wb.save(out)
    book=load_workbook(out,read_only=True)
    check([ws.max_row-4 for ws in book]==[len(pairs),len(details),len(order)], 'incomplete workbook')
    print(len(pairs),len(details),len(order))
    for r in pairs[:6]:
        print(r[:4], [round(x,4) for x in r[4:]])
    print('min host coverage',min(r[-3] for r in details),'max runqueue',max(r[-5] for r in details))
    book.close()


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
