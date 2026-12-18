"""Validate and render the gfx938 device replays and matched pdbench P16 trials."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

from openpyxl import Workbook, load_workbook

from comm_report import sheet

CASES = [(298,25920,1),(1482,25920,5),(1112,76672,1),(2562,76672,3)]
NAMES = {'aiter':'AITER', 'dg_prefix':'DG 分段', 'dg_split':'DG 双段建表',
         'dg_split_reused':'DG 双段复用', 'dg_joined':'DG 合并建表', 'dg_joined_reused':'DG 合并复用'}
CONTROLS = {'1m': ('fix_p4cmap_1m', 5300000, 300000), '256k': ('fix_p4wmap_256k', 9100000, 410000)}
VERSION = '2.1.0+dtk2610.torch2130.2612161609.gef0832'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(f):
    return json.loads(f.read_bytes())


def micro(src, variants):
    summary, detail, files = [], [], []
    for label, stem, names in [('单段 · 卡 0','dg256k_r1',['aiter','dg_prefix']),
                               ('双段 · 卡 8','paired1m_r2',['aiter','dg_split','dg_split_reused','dg_joined','dg_joined_reused'])]:
        require((src/(stem+'.exit')).read_text().strip()=='0',stem)
        meta, *cases = map(json.loads,(src/(stem+'.jsonl')).read_text().splitlines())
        require((meta['arch'].split(':')[0],meta['deepgemm'],meta['torch']) == ('gfx938',VERSION,'2.13.0'), 'version')
        for f, sha in meta['files'].items():
            path = variants / f.split('/variants/')[1]
            require(hashlib.sha256(path.read_bytes()).hexdigest()==sha, str(path))
            files.append([label, path.name, path.relative_to(variants).parts[0], sha])
        require([(r['rows'], r['width'], r['requests']) for r in cases] == CASES, 'missing shapes')
        for r in cases:
            require(r['exact_top511'] is True and r['stride']==2015232 and r['seed']==8345, 'mismatch')
            require(set(r['timings'])==set(names), 'missing measurements')
            shared = [label,'1M' if r['width']==76672 else '256K',r['rows'],r['width'],r['requests']]
            times = {}
            for n in names:
                val = r['timings'][n]
                samples = val['samples']
                require(len(samples)==7, 'sample count')
                for i,x in enumerate(samples,1):
                    require(all(math.isfinite(x[k]) and x[k]>0 for k in ('wall_ms','gpu_span_ms')), 'invalid time')
                    detail.append(shared+[NAMES[n],i,x['wall_ms'],x['gpu_span_ms']])
                times[n] = median(s['wall_ms'] for s in samples)
                require(times[n]==val['wall_median_ms'], 'median')
            alt = times.get('dg_joined', times.get('dg_prefix'))
            saved = times.get('dg_joined_reused')
            summary.append(shared+[times['aiter'],times.get('dg_split'),times.get('dg_split_reused'),alt,
                                   alt/times['aiter']-1,saved,saved/times['aiter']-1 if saved else None,
                                   r['launches'].get('dg_split'),r['launches'].get('dg_joined',r['launches'].get('dg_prefix')),
                                   '一致'])
    return summary, detail, files


def render_micro(wb, src, variants):
    summary, detail, files = micro(src, variants)
    sheet(wb,'单卡实测',[19,10,12,12,11,13,14,14,15,16,15,16,12,12,11],
          'Hy4-Flash · 127 真机单层测试   |   gfx938 · FP8 IndexPool · W4A8 模型路径',
          '相同测试组内比较同卡、同批次的墙钟中位数（ms），每种路径先预热 3 次，再交错计时 7 次。变化为相对同一行 AITER 的耗时变化，负值表示缩短。合成输入，仅验证打分与 Top511 选取。',
          ['分组','桶','查询行','打分宽度','请求数','AITER','DG 分段\n建表','DG 分段\n复用','DG 单段或\n合并建表','建表耗时\n变化','DG 合并\n复用','复用耗时\n变化','分段\n调用数','实际 DG\n调用数','Top511'],summary)
    sheet(wb,'七轮原始值',[21,12,14,15,13,23,11,15,18],
          '单卡墙钟与设备事件  |  毫秒',
          '设备事件时间跨度可能含发射间隙。不能视为纯 kernel 时间。单段与双段组的设备和切分不同，只在同一组内对照。',
          ['分组','桶','查询行','打分宽度','请求数','路径','轮次','墙钟 ms','设备跨度 ms'],detail)
    sheet(wb,'文件核对',[21,36,36,86],'实测源码与本地 Git 构建件核验','逐项比对设备侧读取的 SHA256。Torch 2.13.0，DeepGEMM '+VERSION,
          ['分组','文件','部署目录','SHA256'],files)
    sheet(wb,'阅读说明',[24,60,75],'数据使用边界','服务版本采用 p4jmap，实际运行中的建表和复用频率需由实测确认。此表不外推整机数字。',
          ['项目','方法','限制'],[
          ['输入','固定种子 8345，使用合成 FP8 Q、KV 和 FP32 权重，跨页间隔 2015232 字节，单组临时 logits 上限 128 MiB。','本表不使用模型真实激活。每层真实请求切分、输入分布和并行负载会影响耗时。'],
          ['计时','计入页准备、打分和 Top511，AITER 将 16 头补齐为 32，DG 使用原生 16 头。计时包含设备同步。','参考实现含分段结果拼接。预分配、等待其他流、图捕获和多卡通信会改变实际收益。'],
          ['建表和复用','建表在每次调用重算页计划。复用只在同一步、同一张有效页表时使用，仍要读取当前层数据。','建表与复用分开报告。不能把复用的最佳数字套到所有层。'],
          ['校验','逐行比对完整 Top511。覆盖页界、零长度、尾部，以及无效尾页设为负值或越界。','只验证这些输入上的索引一致性。模型精度仍需单独验证。'],
          ['异常','首次两条命令因容器工作目录为相对路径失败。改正后，第二组因容器默认只暴露 8 张卡，设备 8 不可见。','第二组显式设置 16 张卡可见后成功。早期失败及驱动版本告警、退出日志均保留。未改客户请求或验证标准。']])


def service(folder, bucket):
    result=read(folder/'result.json')
    ctl=read(folder/'p16_control.json')
    state=read(folder/'state.json')
    profile='hy4-flash-'+bucket
    require(result['protocol_version']=='pdbench-1.0' and result['role']=='p'
            and result['profile']==profile and result['repeat']==2, 'profile')
    require(result['declared']['hardware.gpu_count']==result['declared']['serve.tp']==16
            and result['declared']['precision.weights']=='int4_w4a8'
            and result['slo']['ttft_ms']==7000 and ctl['release']==VERSION
            and ctl['control']=='p41q256' and state['synthetic_acceptance_rate_target'] is None
            and state['gpus']==','.join(map(str,range(16))), 'deployment')
    require([i['concurrency'] for i in result['tiers']]==list(range(1,9)), 'incomplete tiers')
    repeat=[]
    for t in result['tiers']:
        c=t['concurrency']
        require(t['num_prompts']==80 and t['runs']==len(t['repeat'])==2, 'unexpected count')
        require(math.isclose(t['input_tpm']/16,t['single_card_input_tpm'],rel_tol=1e-8) and
                math.isclose(t['uncached_input_tpm']/16,t['single_card_uncached_input_tpm'],rel_tol=1e-8), 'TPM')
        for i,record in enumerate(t['repeat'],1):
            raw=read(folder/'p_only'/f'c{c}_r{i}.json')
            require(raw['completed']+raw['failed']==80 and raw['total_output_tokens']==raw['completed'],
                    'unexpected request or output count')
            require(math.isclose(raw['mean_ttft_ms'],record['mean_ttft_ms'],rel_tol=1e-7)
                    and math.isclose(raw['request_throughput'],record['qpm']/60,rel_tol=1e-7), 'raw mismatch')
            repeat.append([bucket.upper(),ctl['trial'],c,i,raw['completed'],raw['failed'],raw['duration'],
                           raw['request_throughput'],raw['mean_ttft_ms'],raw['p99_ttft_ms'],
                           raw['total_input_tokens'],raw['total_output_tokens']])
    score=result['baseline_metrics']
    require(score['card_count']==16 and score['tier_selection']=='capacity.max_tpm', 'tier selection')
    selected=result['tiers'][score['tier']-1]
    for k in ('mean_ttft_ms','single_card_input_tpm','single_card_uncached_input_tpm','prefix_hit'):
        require(math.isclose(selected[k],score[k],rel_tol=1e-8),'baseline field '+k)
    return result,ctl,repeat,selected


def launch_config(folder):
    state = read(folder / 'state.json')
    # Trials differ in the paths used for caches, HF config and profile output.
    effective = {key:state[key] for key in ('role','replica','verification','engram_mode',
                                            'gpus','prefill_opts','argv','environment')}
    return json.dumps(effective,sort_keys=True).replace('/'+folder.name+'/', '/<trial>/')


def render_runs(wb, history, live, buckets):
    summary, tiers, rounds, checks, warmup=[],[],[],[],[]
    for bucket in buckets:
        ref,goal,uncached=CONTROLS[bucket]
        old=history/ref
        new=live/('fix_p4jmap_'+bucket)
        a,ca,ra,ta=service(old,bucket)
        b,cb,rb,tb=service(new,bucket)
        require(a['dataset']==b['dataset'] and ca['placement']==cb['placement']
                and launch_config(old)==launch_config(new)
                and ca['stage']==cb['stage'] and ca['trial']==ref.split('_')[1]
                and cb['trial']=='p4jmap' and a['declared']['engine.vllm_version']==b['declared']['engine.vllm_version']
                and read(old/'preheat/inputs.json')==read(new/'preheat/inputs.json'), 'unmatched inputs/placement')
        for folder,result,ctl,runs,peak in [(old,a,ca,ra,ta),(new,b,cb,rb,tb)]:
            label=bucket.upper()
            trial=ctl['trial']
            rounds.extend(runs)
            for chk in result['checks']:
                checks.append([label,trial,chk['id'],chk['status'],str(chk['detail'])])
            c9,=[v for v in result['checks'] if v['id']=='C9']
            pre=read(folder/'preheat/review.json')
            for row in pre['rows']:
                warmup.append([label,trial,row['c'],row['round'],row['completed'],row['failed'],
                               row['ttft_ms'],row['ttir_delta'],row['hit'],row['preemptions']])
            inp=peak['single_card_input_tpm']
            miss=peak['single_card_uncached_input_tpm']
            summary.append([label,trial,peak['concurrency'],sum(r[4] for r in runs),sum(r[5] for r in runs),
                            peak['qpm']/60,peak['mean_ttft_ms'],peak['p99_ttft_ms'],peak['prefix_hit'],
                            inp,inp/goal,miss,miss/uncached,c9['status'],str(pre['all_warm']),
                            str(result['submission_grade']),result['accuracy']['status']])
            print(label,trial,peak['concurrency'],round(peak['qpm']/60,4),round(peak['mean_ttft_ms'],2),
                  round(inp),round(miss),c9['status'],result['submission_grade'])
        for x,y in zip(a['tiers'],b['tiers']):
            def spread(key):
                v=[z[key] for z in y['repeat']]
                return (max(v)-min(v))/mean(v)
            tiers.append([bucket.upper(),y['concurrency'],x['mean_ttft_ms'],y['mean_ttft_ms'],
                          y['mean_ttft_ms']/x['mean_ttft_ms']-1,x['qpm']/60,y['qpm']/60,y['qpm']/x['qpm']-1,
                          x['prefix_hit'],y['prefix_hit'],x['single_card_input_tpm'],y['single_card_input_tpm'],
                          x['single_card_uncached_input_tpm'],y['single_card_uncached_input_tpm'],
                          y['preemptions'],max(spread('mean_ttft_ms'),spread('qpm')),y['verdict']])
    sheet(wb,'客户负载',[10,15,10,10,10,11,13,13,13,17,13,16,14,10,11,14,17],
          'HY4-Flash W4A8 · 单 P 16 卡   |   客户 pdbench 1.0 实测',
          '按 kit 的 capacity.max_tpm 选档。1M 目标为单卡输入 530 万、未命中 30 万。256K 为 910 万、41 万。平均 TTFT 要低于 7000 ms。自检、精度及目标达成分别判断，供内部分析。',
          ['桶','版本','选档','成功','失败','RPS','TTFT ms','P99 ms','命中占比','单卡输入 TPM','目标占比','未命中 TPM','目标占比','C9','预热稳定','kit 可提交标记','模型精度'],summary)
    sheet(wb,'同并发对照',[10,10,14,14,13,12,12,13,12,12,16,16,16,16,10,13,11],
          '对照 AITER 与 p4jmap 组合   |   同一并发的两轮结果',
          '旧版 1M 为 p4cmap，256K 为 p4wmap。新版同时改变打分算子、页打包与位置复用，无法将整机变化归因于单一改动。波动为新组两轮 TTFT 与 QPM 相对极差中的较大值，超过 3% 时需复核。',
          ['桶','并发','旧 TTFT ms','新 TTFT ms','延迟变化','旧 RPS','新 RPS','RPS 变化','旧命中占比','新命中占比','旧输入 TPM','新输入 TPM','旧未命中 TPM','新未命中 TPM','新抢占','波动占比','新档判定'],tiers)
    sheet(wb,'逐轮',[10,17,10,10,11,11,15,13,15,15,17,13],
          '正式请求   |   客户端每轮 80 条，单 P 输出 1 个 token',
          '两轮分别保留。RPS 取客户端实测。原始量保留完整精度，表格单元格仅限制显示小数位数。',
          ['桶','版本','并发','轮次','成功','失败','时间 s','RPS','TTFT ms','P99 ms','输入总 token','输出总量'],rounds)
    sheet(wb,'预热',[11,16,11,11,11,11,15,12,14,13],
          '独立预热   |   预热请求未混入正式数据',
          '每档最多 3 轮，使用独立后缀。检查后两轮 TTFT 波动、新增 Triton IR 文件、命中和抢占。新增文件数不能单独证明所有类型的编译都已结束。',
          ['桶','版本','并发','轮次','成功','失败','TTFT ms','新增 TTIR','命中占比','抢占'],warmup)
    ws=sheet(wb,'自检',[12,17,11,13,132],'客户工具自检原文','保留全部 WARN 与 FAIL。C9 核对两轮离散度，不等同于客户的吞吐目标。',
             ['桶','版本','检查','结论','详情'],checks)
    for row in range(5,ws.max_row+1):
        ws.row_dimensions[row].height=48


def main():
    parser=argparse.ArgumentParser()
    for name in ('live','variants','history','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--buckets',nargs='+',choices=CONTROLS,default=[])
    parser.add_argument('--profiles', action='store_true')
    args=parser.parse_args()
    wb=Workbook()
    wb.remove(wb.active)
    if args.buckets:
        render_runs(wb,args.history,args.live,args.buckets)
        if args.profiles:
            from mqa_trace_sheets import render
            render(wb,args.live,args.history,CONTROLS,args.buckets)
    render_micro(wb,args.live,args.variants)
    wb.save(args.out)
    saved=load_workbook(args.out,read_only=True)
    require(saved['七轮原始值'].max_row==200 and saved['单卡实测'].max_row==12,'micro rows')
    if args.buckets:
        require(saved['逐轮'].max_row==4+len(args.buckets)*32,'pdbench rows')
    saved.close()


if __name__=='__main__':
    main()
