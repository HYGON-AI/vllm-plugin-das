"""Compare the host timeline before Engram with the subsequent 109 AllGathers.

For each name, run token_ids/rope_trace.py to create layout/NAME.csv and
p_budget/communications.py to create layout/NAME or archive/NAME/comm.
Call python3 -B p_budget/comm_host_windows.py archive layout output.xlsx.
"""
import csv
from collections import Counter
from pathlib import Path
import re
from statistics import mean, median
import sys

from openpyxl import Workbook, load_workbook
from comm_report import sheet

NAMES = {
    'vs_947a_256k': '256K · 947a',
    'fix_p4map_256k': '256K · p4map',
    'fix_p4cmap_256k': '256K · p4cmap',
    'fix_p4map_1m': '1M · p4map',
    'fix_p4cmap_1m': '1M · p4cmap',
}
RANKS = range(16)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(name, windows, collectives):
    # Join all four axes. A rank and step alone are not a unique batch.
    host = {(int(x['step']), int(x['rank'])): x for x in windows}
    data = {(int(x['step']), int(x['rank']), int(x['idx'])): x for x in collectives}
    check(len(data) == len(collectives) == 111 * 80 and len(host) == len(windows) == 80, name)
    for step in range(5):
        ranks = [host[step, rank] for rank in RANKS]
        first = [data[step, rank, 0] for rank in RANKS]
        for x, y in zip(ranks, first):
            check(x['context'] == y['context'] and x['entry_us'] == y['step_cpu']
                  and y['site'] == 'Engram ID', 'mismatched host and collective traces')
        entry = [float(x['entry_us']) / 1000 for x in ranks]
        api = [float(x['api']) / 1000 for x in first]
        t = [api[i] - entry[i] for i in RANKS]
        lo, hi = min(RANKS, key=api.__getitem__), max(RANKS, key=api.__getitem__)
        def delta(field):
            return float(ranks[hi][field]) - float(ranks[lo][field])
        parts = [entry[hi] - entry[lo], delta('ids_payload_ms'), delta('rope_payload_ms'),
                 delta('layout_window_ms')]
        parts += [delta('entry_to_hash_ms') - sum(parts[1:]),
                  t[hi] - t[lo] - delta('entry_to_hash_ms')]
        spread = api[hi] - api[lo]
        check(abs(sum(parts) - spread) < 1e-5, 'incomplete timing breakdown')
        tokens = int(re.search(r'execute_context_\d+\((\d+)\)', first[0]['context'])[1])
        key = [name, step, tokens, int(ranks[0]['new_requests'])]
        delays = key + [lo, hi, spread] + parts
        lasts, same, total, before, overlap = Counter(), 0, 0.0, 0.0, 0.0
        for idx in range(2, 111):
            group = [data[step, r, idx] for r in RANKS]
            check(len({(x['seq'], x['group'], x['site'], x['input_bytes'], x['context'])
                       for x in group}) == 1 and all(x['collective'] == '_allgather_base'
                       and x['step_cpu'] == ranks[r]['entry_us'] for r, x in enumerate(group)),
                  'misaligned AllGather')
            calls, starts, ends = ([float(x[col]) for x in group] for col in ('api', 'start', 'end'))
            last = max(RANKS, key=calls.__getitem__)
            lasts[last] += 1
            same += int(last == max(RANKS, key=starts.__getitem__))
            total += mean(e - s for e, s in zip(ends, starts)) / 1000
            before += mean(max(0, min(e, calls[last]) - s)
                           for e, s in zip(ends, starts)) / 1000
            overlap += max(0, min(ends) - max(starts)) / 1000
        check(0 <= before <= total and 0 <= overlap <= total, 'invalid intervals')
        slow = '、'.join(f'{r} ({n})' for r, n in lasts.most_common(3))
        batch = key + [total, before, before / total, overlap, same, slow]
        detail = []
        for rank, x in enumerate(ranks):
            fields = ['ids_payload_ms', 'rope_payload_ms', 'layout_window_ms', 'entry_to_hash_ms']
            detail.append(key + [rank, entry[rank] - min(entry),
                          *[float(x[f]) for f in fields], t[rank], api[rank] - min(api), lasts[rank]])
        yield batch, delays, detail


def main(archive, layout, output):
    wb = Workbook()
    wb.remove(wb.active)
    batches, delays, detail, summaries = [], [], [], []
    keys = ['采样组', '步骤', '批内 token', '新请求']
    for key, label in NAMES.items():
        folder = layout / key if (layout / key).is_dir() else archive / key / 'comm'
        windows = read(layout / (key + '.csv'))
        results = list(compare(label, windows, read(folder / 'per_rank.csv')))
        for b, d, r in results:
            batches.append(b)
            delays.append(d)
            detail.extend(r)
        summary = [label, len(windows)] + [median(float(x[k]) for x in windows)
                  for k in ('ids_payload_ms', 'rope_payload_ms', 'layout_window_ms', 'entry_to_hash_ms')]
        summaries.append(summary + [min(b[2] for b, _, _ in results), max(b[2] for b, _, _ in results)])
    sheet(wb, '准备阶段', [22, 12, 17, 17, 17, 19, 18, 18],
          'HY4-Flash 单 P  ·  16 卡通信前的 CPU 时间窗口',
          '5 个步骤 × 16 个 rank。时间列为各窗口中位数，单位 ms。各组批次大小不同，不能将列差解释为吞吐收益。均为旧 AITER 路径。',
          ['采样组', '观测数', '输入 ID 准备', 'MRoPE 准备', '布局附近', '进入至哈希', '最小批 token', '最大批 token'], summaries)
    sheet(wb, 'AllGather', [22, 9, 13, 11, 15, 15, 13, 16, 15, 30],
          '每步 109 次 AllGather  ·  按 16 个 rank 平均后累计，单位 ms',
          '提交前指该设备事件与最后一个 rank 进入对应 HIP 调用之前时段的交集。它可能包含传输。共同执行窗口是所有卡执行区间的交集，不能解释成纯传输。',
          keys + ['设备耗时', '提交前', '提交前占比', '共同执行窗口', '最晚提交和最晚启动同卡次数', '最晚提交 rank（次数）前三'], batches)
    sheet(wb, '首次通信', [22, 9, 13, 11, 11, 11, 13, 13, 13, 13, 13, 15, 15],
          'Engram ID AllToAll  ·  最晚与最早提交的 rank 时间差，单位 ms',
          '同一步取最晚减最早。总差等于最后六列之和。负数表示该区间追回时间。采样窗口包含 CPU 调度等开销，不能当作函数独占耗时。',
          keys + ['最早 rank', '最晚 rank', '提交总差', '进入时差', '输入 ID', 'MRoPE', '布局附近', '其余哈希前', '哈希到提交'], delays)
    sheet(wb, '逐卡', [22, 9, 13, 11, 9, 14, 14, 14, 14, 14, 14, 14, 15],
          '逐卡 CPU 窗口  ·  每步按 rank 0 至 15 排列，单位 ms',
          '进入偏移、提交偏移分别相对该步最早进入和最早发起 Engram ID 通信的卡。最后一列统计该卡在 109 次 AllGather 中最晚发起 HIP 调用的次数。',
          keys + ['rank', '进入偏移', '输入 ID', 'MRoPE', '布局附近', '进入至哈希', '进入至提交', '提交偏移', '最晚提交次数'], detail)
    wb.save(output)
    reviewed = load_workbook(output, read_only=True)
    check([ws.max_row for ws in reviewed] == [9, 29, 29, 404], 'incomplete workbook')
    reviewed.close()
    for i in (2, 5, 10, 20):
        print(batches[i], delays[i])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
