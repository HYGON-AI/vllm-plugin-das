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
    pairs = sheet('在线分词对比','在线分词实验  |  各档两轮，按相同角色、分桶与并发对照',
        'P 对照为图修复后原分词。D 对照为对应分桶原服务，256K 后续另有动态 IndexPool 改动。延迟为 P 的 TTFT 或 D 的 TPOT。预填和其他为含预热的服务端均值。末四列为两轮实测极值。自检情况见检查项。',
        '分桶|角色|并发|原 RPS|新 RPS|RPS 变化|原延迟 ms|新延迟 ms|延迟变化|原预填 ms|新预填 ms|原其他 ms|新其他 ms|原命中率|新命中率|原 RPS 低|原 RPS 高|新 RPS 低|新 RPS 高',
        [10,9,9,11,11,13,15,15,13,15,15,15,15,14,14,14,14,14,14],
        [None,None,num,dec,dec,pc,dec,dec,pc]+[dec]*4+[hit]*2+[dec]*4)
    for tag, values in diffs:
        row(pairs,ids[tag][:2]+values)
