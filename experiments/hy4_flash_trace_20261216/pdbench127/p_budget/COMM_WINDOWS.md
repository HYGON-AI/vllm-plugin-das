# HY4-Flash 单 P 的通信提交时差

本次用旧 AITER 路径的五组诊断 trace 作为对照。每组 16 个 rank、5 个完整步骤，共 400 个 rank 步骤。采集影响主机发射节奏。下表只解释这几组样本，无法直接推导客户吞吐或换成 DeepGEMM 后的收益。

## 如何读表

- 先匹配步骤、进程组、通信序号、调用点、输入字节、批次标记和主机进入时间。不同 rank 沿用原始时钟。每个设备 kernel 和外层 nccl 标注只统计一次。
- 每步去掉两次 Engram AllToAll，余下 109 次 AllGather。对每次操作取 16 个 rank 中最晚进入对应 HIP 启动调用的时刻。设备 kernel 早于该时刻的部分计入“提交前”。对每个 rank 分别累计后，16 卡均值之比为“提交前占比”。早到的卡可能已在搬数据。该比例不能解释成可消除的空泡占比。
- “首次通信”单独看 Engram ID，选择最早和最晚发起调用的两个 rank。用切片事件之间的 CPU 间隔估计 token ID、MRoPE 的准备窗口。用全局输入最后一个切片结束到下一次 lift_fresh 估计 PCP 布局附近的窗口。窗口可能含调度及其他 Python 工作，未证明布局代码本身耗时。
- 256K 旧 947a 的步骤 2 调度 4,744 token。109 次 AllGather 中 rank 5 最晚提交 64 次，rank 10 为 44 次，rank 0 为 1 次。16 卡平均累计设备时间 186.074 ms，其中 172.974 ms 在最晚提交之前。首次 Engram ID 的最早与最晚是 rank 15 和 5，提交相差 39.038 ms，其中进入时差 10.374 ms，输入 ID 准备差 8.131 ms，MRoPE 差 0.064 ms，布局附近差 0.977 ms。
- 在另一组 256K p4cmap 的 4,730 token 步骤，提交前占比约 90.48%。同组两个约 19,000 token 的步骤约为 0%。两组 1M 的十步均为 40,960 token，提交前占比均不超过 3.51%。当前样本支持按实际调度量分层分析。没有把不同输入量或不同版本的差异认定为单一优化收益。
- 下次对比保留完整的无 profile 成绩。另抓同桶、相近实际 token 数和新请求数的 16 卡 trace，先确认每个 rank 的新 kernel，再核对最迟提交、提交前占比、各卡设备时长。优先关注小批次反复晚发射和新路径逐层同步。大批次单独看设备共同执行窗口及算子耗时。

## 复算

在 pdbench127 目录执行，使用 Python 3.11 和 openpyxl。将每组原始 trace 放在对应的 SRC 目录。下列前两条命令对每组各执行一次，最后一条汇总 5 组。NAME 依次取 vs_947a_256k、fix_p4map_256k、fix_p4cmap_256k、fix_p4map_1m、fix_p4cmap_1m。

```bash
mkdir -p layout
python3 -B token_ids/rope_trace.py "$SRC" "${NAME##*_}" "layout/$NAME.csv"
python3 -B p_budget/communications.py "$SRC" "layout/$NAME"
python3 -B p_budget/comm_host_windows.py . layout host.xlsx
```

随附压缩包包含复算所需的逐卡 CSV。直接执行最后一条命令即可从 CSV 重建表格。原 trace 的校验值见每组的 files.csv。
