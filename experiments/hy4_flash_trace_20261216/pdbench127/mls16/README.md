# HY4-Flash W4A8 单 P 的 MegaMoE 诊断与 Engram 到达时间

本目录基于插件提交 `885a8416`。只在本地完成 CPU 检查及已有 trace 的离线分析。未在 HCU 上运行本目录的用例。未更换权重、服务配置、客户 pdbench 或计分逻辑。以下诊断不提供吞吐、模型精度或提交资格结论。

## 旧版 g1b0abc 的 Engram 通信

`arrival.py` 读取一次 16 卡 torch profiler 采样的全部 rank。在同一时间基准、同一执行步骤、同一通信序号下，用 correlation 对齐设备 kernel 与 CPU 侧 HIP API 开始时间。只统计每步 Engram 的第一笔整数 ID 交换，每卡有 16 × 4 × 4608 个 int32 元素。后一笔 BF16 表行返回和注意力 AllGather 不在此统计中。

| 旧实验 | 步数 | 最早至最晚 API 间隔 | 进入 execute_context 时差 | 进入后至哈希前新增时差 | 哈希开始至 API 新增时差 | 各卡设备平均耗时 | 末个 API 开始前占用的设备时间均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1M 离线 EPLB | 5 | 87.20 ms | 39.86 ms | 46.66 ms | 0.68 ms | 38.74 ms | 38.67 ms |
| 256K 就近绑核 | 5 | 13.45 ms | 5.16 ms | 8.08 ms | 0.21 ms | 6.99 ms | 6.93 ms |

每步固定选最早和最晚进入 HIP API 的两个 rank，按同一对 rank 追溯各阶段的有符号时差。前四个时差列满足总时差等于三段之和。后两列是设备区间统计，不能与前面的时差相加。每步 16 张卡共同执行该通信的交集约 38 微秒，不能用作独立带宽实测。两组实验的绑定、映射和请求有差异，不可归因于桶长或 EPLB 单一因素。

1M 第 5 步的 93.24 ms 提交时差中，39.26 ms 在进入步骤时已有，53.12 ms 在进入步骤后至哈希前形成。该段内，两次 aten::slice 之间最长的未记录 CPU 算子或 HIP API 的间隔，最晚提交者为 46.51 ms，最早提交者为 14.31 ms。这里可能有 Python、调度、内存分配或 profiler 自身开销。不能据此认定 CPU 空闲、算子本身慢或换通信库可省下全部时差。建议下一轮单独记录输入准备、PCP 元数据、Host 到设备的复制和线程调度，另用无 profiler 的正式测试复核。

## 新版 ef0832 启动异常

换入 ef0832 的服务在启动阶段报 0x29。16 个 rank 均打印 IPC 缓冲区信息，单卡 local 约 6985.79 MiB，P2P 约 235.24 MiB。11 份非空转储中的 22 条融合算子记录与预期的 rank、卡数、每卡专家数、容量、隐藏维度、top-k、clamp 特征吻合。另 4 份为空。`audit.py` 基于本次记录做一致性检查，字段位置来自比对推断，没有已确认的 ABI 定义。没有从中确定触发异常的指令、实际行数、层号或根因。仅导出数字汇总。

PCP16 下调度预算 40960，插件按每卡 2560 行加每请求最多两行取上界，受全局上界约束，随后对齐至 4 行，固定版本的包再对齐至 64 行。max_num_seqs 取 1024 时容量为 4608，取 64 时为 2688。15 个旧采样步骤最高 2562 行。该样本不代表所有合法输入。单层用例直接选择工作区容量，避免改变调度策略。正式服务修改 max_num_seqs 也会改变 Engram 交换的行数和调度上限，须另做对照。

## 离线复核

在本目录中执行。MODEL 为原始 W4A8 目录，MLS_WHEEL 为 ef0832 包路径，EVIDENCE 为保存了 ef0832 和 prepare 的目录。两个 CAPTURE 路径各含 16 份原始 trace。缺少可选文件时，unittest 的相应跳过项不计为已通过。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MODEL MLS_WHEEL EVIDENCE
python3 -B -m unittest -v tests test_audit
python3 -B ../tests_mls_adapter.py -v
python3 -B probe.py --model "$MODEL"
python3 -B audit.py "$EVIDENCE/ef0832" "$EVIDENCE/prepare/measured/HY4_P_MegaMoE_rank.csv"
python3 -B arrival.py "$CAPTURE_1M" "$CAPTURE_256K" > arrival_detailed.csv
```

## 下次独占时段的单层用例

只在节点已交接且重新授权后运行。依赖现有 127 主机目录下的 controller.py、handover.py、day.json、kit_sources.json 和专用容器。将 mls16 与 controller.py 放在同一父目录中。默认 CPU 用例不访问设备。主机入口不清除 STOP，不轮询等待，不自动重试，不停止其他进程。手工一次只运行一项。每次先检查预约标记、容器、独占锁和两次 hy-smi、pod、设备 PID 结果。容器内超时 300 秒。出现设备异常立即终止后续验证并保存日志。

```bash
python3 -B mls16/run_once.py --case layout --transport ipc --capacity 64
python3 -B mls16/run_once.py --case smoke --transport ipc --capacity 64 --previous "$LAYOUT_DIR"
```

- layout 只查原生布局，不分配 MegaMoE 工作区。smoke 固定每卡 3、17、63、64 行，对比原生持久 5D 和自动从 3D 重排的输出。每档新容量都要对应的 layout 记录。
- 正确性通过后，逐次独立比较 2048、2688、3072 和 4608 的容量。trace 要求对应容量的 smoke 通过，回放 296、888、1190、1482、2074、2562 行。boundary 包含全空、单个空 rank、容量前一行和满容量。profile 需通过 trace，按全局 40960 行连续切块模拟一种启动形状。profile65 仅用于容量 4608，要求 profile 先通过，模拟 65536 行切块。两种模拟都不复刻 vLLM 编译环境。fabric 需另行确认平台支持，并从布局重新核对。
- 原始层 1 的 512 个路由专家，H 和 IH 均为 1536，每卡 32 个专家。真实权重、合成输入和合成路由，不重现现场专家偏斜。每个非空输入选首、中、末行，用独立的 CPU 参考逐行检查相对 L2 小于 0.04。所有输出检查有限性。smoke 另做 3D 与 5D 全量比对。二者共用融合内核，不能代替独立模型精度验证。
- 各卡记录 prepare 与 launch 完成位置。只有完整的 16 份顺序正确日志、数值通过且进程成功退出才保存 passed.json。用例插入了同步操作，不能用日志时间计算稳态收益。后续需要分开进行连续异步复用检查、预热后的算子测量及客户原始负载的服务回归。

## 版本与转储核查

下列入口只读本地归档。ARCHIVE 是 hy4_flash_pd_20261213 目录。比较记录中的 4 次成功启动采用不同的主机设置，不能排除 127 独有的驱动问题。队列按同一个 rank 中相同的 queue、packet index、特化、启动维度及完整参数内容归组。不同的 stream 标签仍保存在 CSV 中。归组结果不能定位故障的第一条指令。只导出经过筛选的汇总，无内存地址和参数正文。

~~~bash
python3 -B check_versions.py "$ARCHIVE" "$MLS_WHEEL"
python3 -B queue_report.py "$EVIDENCE/ef0832" "$EVIDENCE/prepare/measured/HY4_P_MegaMoE_rank.csv" "$EVIDENCE/../long_context/runs" "$OUT"
~~~
