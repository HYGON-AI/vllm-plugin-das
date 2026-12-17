"""Compare like-for-like experimental tiers and derive throughput feasibility bounds."""
from collections import defaultdict
import statistics


def budget(record, point):
    """Assuming the same token mix. Time limits are optimistic necessary conditions."""
    assert record['concurrency'] == point['tier']
    restrictive, fraction = min(point['target_fraction'].items(), key=lambda kv: kv[1])
    target = point['rps'] / fraction
    mean_budget = 1000 * point['tier'] / target
    tokens = record['mean_output_tokens']
    p = restrictive != 'single_card_output_tpm'
    if not p and tokens <= 1:
        raise ValueError('Missing decode work')
    assert (p and tokens == 1) or (not p and round(tokens) == tokens)
    # With a single output token TTFT alone bounds service time. On D we allow
    # zero TTFT to obtain the most optimistic decode-only interval.
    return [point['tier'], point['rps'], target, 1 / fraction,
            {'single_card_input_tpm':'总输入', 'single_card_uncached_input_tpm':'未命中输入',
             'single_card_output_tpm':'输出'}[restrictive], mean_budget, record['mean_ttft_ms'],
            None if p else record['mean_tpot_ms'], None if p else mean_budget/(tokens-1)]


def repeated(record, point, lines):
    by_id = {r['tier']:r for r in lines}
    rows = [by_id[f"c{point['tier']}_r{i+1}"] for i in range(len(record['repeat']))]
    samples = [r['qpm']/60 for r in record['repeat']]
    if any(int(r['failed']) for r in rows):
        raise ValueError('Cannot compare a tier with failures')
    return dict(rps=point['rps'], lo=min(samples), hi=max(samples), delay=point['delay_ms'],
                hit=point['hit'], other=statistics.mean(float(r['residual_ms']) for r in rows),
                prefill=statistics.mean(float(r['prefill_ms']) for r in rows))


def matched(groups):
    for tag, control in [('segment_pencode_256k_p','fix_pfix_256k_p'),
                         ('segment_pencode_1m_p','segment_psegment_1m_p'),
                         ('segment_pn1encode_256k_p','segment_pencode_256k_p'),
                         ('segment_pn1encode_1m_p','segment_pencode_1m_p'),
                         ('segment_pn1wideencode_256k_p','segment_pwideencode_256k_r2_p'),
                         ('segment_pn1wideencode_1m_p','segment_pwideencode_1m_p'),
                         ('segment_pwideencode_256k_r2_p','segment_pencode_256k_p'),
                         ('segment_pwideencode_1m_p','segment_pencode_1m_p'),
                         ('segment_pcompactencode_1m_p','segment_pencode_1m_p'),
                         ('trial_pmap_256k_p','fix_pfix_256k_p'),
                         ('trial_pmapencode_256k_p','segment_pencode_256k_p'),
                         ('trial_pmapencode_1m_p','segment_pencode_1m_p'),
                         ('render_prender_256k_p','fix_pfix_256k_p'),
                         ('render_prender_1m_p','segment_psegment_1m_p'),
                         ('segment_dencode_1m_d','base1m_d'),('segment_dencode_256k_d','base256k_d')]:
        if tag not in groups or control not in groups:
            continue
        for tier in sorted(set(groups[tag]).intersection(groups[control])):
            ref = groups[control][tier]
            new = groups[tag][tier]
            yield tag, [tier, ref['rps'], new['rps'], new['rps']/ref['rps']-1,
                        ref['delay'], new['delay'], new['delay']/ref['delay']-1,
                        ref['prefill'], new['prefill'], ref['other'], new['other'],
                        ref['hit'], new['hit'], ref['lo'], ref['hi'], new['lo'], new['hi']]


def views(sheet, num, dec, pc, hit):
    bounds = sheet('达标所需吞吐','最高并发档  |  维持本档每请求 token 数和前缀命中率',
        '所需 RPS 同时满足该角色各项 TPM。平均耗时上限按并发 ÷ 所需 RPS 换算，假设并发始终占满。单 D 的理想 TPOT 上限还假设 TTFT 为零。均为推算，不能当作实测或客户延迟线。',
        '分桶|角色|试验|并发|实测 RPS|所需 RPS|所需倍数|限制项|平均耗时上限 ms|实测 TTFT ms|实测 TPOT ms|理想 TPOT 上限 ms',
        [10,9,23,9,12,12,12,16,22,17,17,24],[None]*3+[num,dec,dec,dec,None]+[dec]*4)
    return bounds,defaultdict(dict)


def pairs(sheet, row, groups, ids, num, dec, pc, hit):
    diffs = list(matched(groups))
    if not diffs:
        return
    pairs = sheet('同档对照','服务实验  |  各档两轮，按相同角色、分桶与并发对照',
        '图范围与 MQA 试验对照均启用在线并行分词。EPLB 各组保持相同分词设置。延迟为 P 的 TTFT 或 D 的 TPOT。预填和其他为含预热的服务端均值。末四列为两轮实测极值。自检情况见检查项。',
        '分桶|角色|改动|并发|原 RPS|新 RPS|RPS 变化|原延迟 ms|新延迟 ms|延迟变化|原预填 ms|新预填 ms|原其他 ms|新其他 ms|原命中率|新命中率|原 RPS 低|原 RPS 高|新 RPS 低|新 RPS 高',
        [10,9,24,9,11,11,13,15,15,13,15,15,15,15,14,14,14,14,14,14],
        [None,None,None,num,dec,dec,pc,dec,dec,pc]+[dec]*4+[hit]*2+[dec]*4)
    for tag, values in diffs:
        label = ('就近绑核，保持图配置' if 'pn1' in tag else '扩大分段图覆盖' if 'wideencode' in tag else 'MQA 页压紧' if 'compactencode' in tag
                 else '在线分词下加 EPLB' if 'pmapencode_' in tag else '离线 EPLB 无副本' if 'pmap_' in tag else '渲染线程设为 4' if 'prender_' in tag else '在线并行分词')
        row(pairs,ids[tag][:2]+[label]+values)


def history(root, sheet, row, num, dec, pc):
    import csv
    from pathlib import Path
    ref = Path(__file__).with_name('prior_internal.csv')
    with ref.open() as src:
        old = list(csv.DictReader(src))
    legacy = sheet('历史同档提升','12 月 16 日白天  |  内部脚本，保持并发和负载一致',
        '此处使用旧版内部 256K 桶 105,985/832、1M 桶 309,249/532 的输入和 D 输出。P 输出 1。每个窗口 1,200 条，每轮一次。不能与本工作簿其他页面的 pdbench 数值直接相除。原记录见压缩包 history。',
        '分桶|角色|并发|初版 RPS|第二轮 RPS|第三轮 RPS|第三轮比初版|第三轮比第二轮',
        [13,12,13,18,18,18,22,22],[None,None,num,dec,dec,dec,pc,pc])
    for r in old:
        base,mid,new = [float(r[k+'_rps']) for k in ('initial','second','third')]
        row(legacy,[r['bucket'],r['role'],int(r['concurrency']),base,mid,new,new/base-1,new/mid-1])
    incomplete = root/'incomplete_base256k_p/latency_c1_c6.csv'
    if not incomplete.exists():
        return
    def read(path):
        with path.open() as h:
            records = list(csv.DictReader(h))
        assert all(int(x['completed'])==80 and not int(x['failed']) for x in records)
        return {x['tier']:x for x in records}
    def mean(data,tier,key):
        return statistics.mean(float(data[f'c{tier}_r{i}'][key]) for i in (1,2))
    tab=sheet('夜间同档提升','客户 pdbench  |  256K 单 P，首轮已完成的 6 档对照',
        '首轮在并发 7 预热时中断。各行仅比较同一并发下各两轮完整记录，每轮 80 条。夜间首轮已包括白天的优化。C9 波动详见检查项，表中变化未排除环境波动。未完成组不纳入正式选档。',
        '对比首轮|并发|首轮 RPS|新 RPS|RPS 变化|首轮 TTFT ms|新 TTFT ms|TTFT 变化|首轮预填 ms|新预填 ms|首轮其他 ms|新其他 ms',
        [23,10,12,12,13,18,16,14,17,16,17,16],
        [None,num,dec,dec,pc,dec,dec,pc,dec,dec,dec,dec])
    baseline=read(incomplete)
    for mode,label in [('fix_pfix_256k_p','图内存修复'), ('segment_pencode_256k_p','修复与在线分词')]:
        f=root/mode/'latency.csv'
        if not f.exists():
            continue
        trial=read(f)
        for tier in range(1,7):
            values=[label,tier]
            for key in ('rps','client_ttft_ms','prefill_ms','residual_ms'):
                v1,v2=mean(baseline,tier,key),mean(trial,tier,key)
                values.extend([v1,v2])
                if key in ('rps','client_ttft_ms'):
                    values.append(v2/v1-1)
            row(tab, values)
