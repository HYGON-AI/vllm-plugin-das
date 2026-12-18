"""Reconcile the three retained AITER captures, then export a P16 workbook."""
import json
import sys
from pathlib import Path
from statistics import mean

from openpyxl import Workbook, load_workbook

from comm_report import sheet
from comm_view import read

RUNS = {'fix_p4map_256k': '256K · p4map', 'fix_p4wmap_256k': '256K · p4wmap', 'fix_p4cmap_1m': '1M · p4cmap'}
FIELDS = dict(aiter='MQA', top512='IndexPool adaptive TopK', mask='IndexPool mask',
              scores='IndexPool scores', top511='IndexPool pack')


def main(archive, windows, replay, output):
    wb = Workbook()
    wb.remove(wb.active)
    summary, steps, layers, cases = [], [], [], []
    for run, label in RUNS.items():
        src = windows / run
        info = json.loads((src / 'contexts.json').read_text())
        samples = read(src / 'samples.csv')
        detail = read(src / 'layers.csv')
        groups = {row['group']: row for row in read(archive / run / 'p_groups.csv')}
        assert len(samples) == info['active'] and len(detail) == 12 * len(samples)
        assert len(read(src / 'ranks.csv')) == 16 * len(detail)
        assert len(read(src / 'files.csv')) == 16
        def avg(key):
            return mean(float(r[key]) for r in samples)
        for key, group in FIELDS.items():
            assert int(groups[group]['n_steps']) == len(samples)
            assert abs(avg(key) - float(groups[group]['ms_step'])) < .001, (run, group)
        assert avg('deepgemm') == 0
        summary.append([label, f"{len(samples)} / {info['slots']}", avg('tokens'), avg('calls'),
                        avg('span'), avg('aiter'), avg('aiter') / avg('span'), avg('top512'),
                        avg('mask'), avg('scores'), avg('top511'), avg('other'), avg('gap'),
                        avg('overlap'), avg('first_lead_mean')])
        print(run, 'window, aiter, top512, gap', [round(avg(k), 5) for k in ('span','aiter','top512','gap')])
        for rows, target, suf in [(samples, steps, '_mean'), (detail, layers, '')]:
            for row in rows:
                values = [label, int(row['step']), int(row['req']), int(row['tokens'])]
                if not suf:
                    values.append(int(row['layer']))
                items = ['calls', 'span', 'aiter', 'top512', 'mask', 'scores', 'top511', 'other',
                         'gap', 'overlap', 'start_spread'+suf, 'end_spread'+suf, 'first_lead'+suf]
                values.extend(float(row[k]) for k in items)
                target.append(values)
    for line in replay.read_text().splitlines():
        record = json.loads(line)
        if 'rank' not in record:
            assert record['layout']['exact'] and record['scoring']['identical']
            continue
        ranks = record['rank']
        assert sorted(r['rank'] for r in ranks) == list(range(16))
        assert record['scenario'] in ('shared', 'disjoint')
        fields = ['rows','calls_before','calls_after','copies_before','copies_after','pages_before','pages_after']
        cases.append([record['bucket'].upper(), '共享' if record['scenario']=='shared' else '独立',
                      ' + '.join(map(str,record['scheduled'])), record['width'],
                      *(mean(r[k] for r in ranks) for k in fields)])
    sheet(wb,'总览',[23,15,17,15,15,15,15,14,14,14,14,14,14,14,19],
          'HY4-Flash W4A8  |  单 P · PCP16 / EP16  |  历史 AITER 算子耗时',
          '每卡每个有效步平均，12 个索引层累计，单位为毫秒。仅含打分至 Top511 输出区间。各组调度量不同，不可由组间差值推算加速比。新 DeepGEMM 路径尚未上卡。',
          ['存档','有效步 / 总步','调度 token','打分次数','窗口合计','AITER','AITER 占比','Top512','掩码','分数整理','Top511','其他','同流空档','交叠修正','首个发射提前量\n层均值'],summary)
    for title, detail, grid in [('逐步',False,steps),('逐层',True,layers)]:
        sheet(wb,title,[23,10,11,16]+([10] if detail else [])+[14]*13,
              '历史 AITER  |  '+title+'分解  |  16 个 rank 的平均值',
              '时间单位为毫秒。步号与层号从 0 起，步号只计有效步。起止差为同一层 16 个 rank 最早与最晚时刻之差。逐步页的起止差和提前量对 12 层取均值，其他耗时在 12 层求和。',
              ['存档','步号','请求数','调度 token']+(['层号'] if detail else [])+
              ['打分次数','窗口合计','AITER','Top512','掩码','分数整理','Top511','其他','同流空档','交叠修正','开始差','结束差','发射提前量'],grid)
    sheet(wb,'CPU 回放',[14,14,44,15,15,14,14,14,14,15,15],
          'DeepGEMM 两种实现的调用次数  |  合成页表，未测设备耗时',
          '按 16 个 rank 取平均，每卡每层。前为逐段打分 p4drmap，后为相容分段合并与页去重 p4jmap。页数计入重复打包。AITER 未参与本页对比。',
          ['分桶','前缀页','各请求的调度 token','打分宽度','查询行数','打分前','打分后','打包前','打包后','页数前','页数后'],cases)
    sheet(wb,'阅读说明',[24,61,67],'如何使用这份记录','历史 trace 用于定位算子。CPU 回放用于筛选实现。正式性能只能由实际设备上的客户 pdbench 给出。',
          ['项目','统计口径','解释与限制'],[
          ['窗口','分别在每个索引层选取第一笔 MQA 打分至最后一笔 Top511 输出，按同一设备流统计。','未计入打分前的页打包和输出后的索引展开，也未覆盖其他流。AITER 占比的分母是这些窗口的合计。'],
          ['交叠与空档','各个设备事件时长相加，减交叠、加空档得到窗口时长。','极短的交叠可能来自计时精度。同流空档不能代表整卡的空闲时间。'],
          ['发射提前量','设备首个打分算子开始时刻减去对应 HIP 调用开始时刻。','它包含流中靠前的工作。不能与窗口时长相加，不能作为可消除的等待。'],
          ['调度量','调度 token 取自 execute_context，指这一步处理的 token。','它与请求的完整上下文长度、客户端并发、单个 rank 的查询行数均有区别。'],
          ['存档限制','p4wmap 只有 4 个有效步，另有 1 个空步，保留作诊断。','三组数据均为旧版 AITER。未来测试要求 16 卡一致且至少 5 个有效步。'],
          ['验收','相同输入先比两种后端的 Top511 索引，再看设备内核、打包、同步和通信。','正式跑分和采样分离。比较相同并发下 TTFT、RPS、单卡输入和未命中 TPM，并核实实际命中率。']])
    wb.save(output)
    saved = load_workbook(output, read_only=True)
    assert [s.max_row - 4 for s in saved] == [3,14,168,12,6]
    assert abs(saved['总览']['F7'].value - 191.0207) < .001
    saved.close()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
