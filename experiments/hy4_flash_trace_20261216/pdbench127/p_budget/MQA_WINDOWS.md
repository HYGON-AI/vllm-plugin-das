# HY4-Flash P16 索引打分与选取耗时

本报告只读单 P 的历史 Torch Profiler 记录。单个窗口从索引层第一笔 MQA 打分的设备开始时刻，到同一层最后一笔 Top511 输出的设备结束时刻。窗口内保留多段计算之间的其他工作。首次打分之前的页准备、最终输出之后的展开及其他流的工作均不在窗口中。观察设备阶段时要同时看完整步、同期其他流和正式测试，避免遗漏准备成本。

每条记录以 HIP correlation 对应的主机发射时间关联到同一线程的 attention 调用，核对 W4A8 配置的 42 层及 12 个稀疏打分位置。保留同一时间基准上的 16 卡数据，逐层计算跨卡起止时差。先按 rank 取均值，再对 12 层的时间求和。对同一存档中的有效步等权取平均。极短事件有交叠时按时间并集计算空档。首笔发射提前量包含前序同流工作，不属于可直接消除的耗时。

| 旧版 AITER 存档 | 有效步 / 采集步 | 窗口 ms | MQA ms | Top512 ms | 同流空档 ms |
|---|---:|---:|---:|---:|---:|
| fix_p4map_256k | 5 / 5 | 39.809 | 25.942 | 9.032 | 0.001 |
| fix_p4wmap_256k | 4 / 5 | 28.979 | 18.789 | 6.673 | 0.006 |
| fix_p4cmap_1m | 5 / 5 | 255.080 | 191.021 | 34.273 | 0.010 |

两组 256K 的调度量不同。第二组有一个空步，仅用于诊断。1M 每步调度 40960 个 token。各组均未执行 DeepGEMM 新路径，不能用各组差异或窗口占比估算整机加速比。

## 复核原始资料

从 pdbench127 目录执行，ARCHIVE 存放原始三组采样及 p_groups.csv，REPLAY 来自 INDEX_PAGES.md 的 CPU 回放。使用 Python 3 和 openpyxl，保持断言开启。mqa_windows.py 也能独立处理新采样，mqa_report.py 专用于复核本次历史记录。

```bash
set -eu
for tag in fix_p4map_256k fix_p4wmap_256k fix_p4cmap_1m; do
  python3 -B p_budget/mqa_windows.py "$ARCHIVE/$tag/profiles/p16" "$OUT/$tag"
done
python3 -B p_budget/mqa_report.py "$ARCHIVE" "$OUT" "$REPLAY" "$OUT/report.xlsx"
```

## 下次上机

将控制目录、独立诊断脚本 trace_only.py 和 kit_sources.json 对应的 SHA256 成套同步并校验。保留上一版。客户 kit 和正式请求体不变。正式计时结束后再单独采样，扩展试验最多采集 8 步，核对 16 卡一致且至少 5 个有效步。缺卡、层次不符或混用两种打分后端均需排查。保存失败记录，不修改正式结果。

先按 DG_MQA.md 比较 AITER 与 DeepGEMM，再按 INDEX_STEP.md 和 INDEX_PAGES.md 分别验证元数据复用与合并打包。每组需检查 16 个进程的调用记录和实际设备内核。原始实现预期每步 109 次 AllGather，位置复用后预期 98 次。每步另有两次 Engram AllToAll。最终隐藏状态 AllGather 发生在模型返回后、采样前。相同并发条件下比较 TTFT、输入和未命中 TPM、错误及抢占，不能只比较局部窗口。

## 首次打分前的工作

prefix.csv 每行对应一次有效步的一张卡。prefix_ms 是 12 个索引层在打分流上从该 attention 调用的首项设备工作到首笔打分的时间之和。其中可能有索引键、位置、KV 相关通信、量化和其他设备工作，不能直接归为页打包。prefix_gap_ms 与 max_gap_ms 分别是这些区间里未覆盖时间之和及最大的单段间隔。只按同一层关联到的事件计，不能当作整个设备的空闲时间。

dtoh_count、dtoh_bytes、dtoh_device_ms 和 dtoh_api_ms 只统计上述区间内已关联的 DtoH 拷贝。dtoh_layers 保留对应层号。设备到主机的拷贝和主机 API 耗时可能与设备其他工作重叠，不能和窗口直接相加。由复制次数判断计划复用情况时，还要查看复制尺寸、层号、其他同步点以及是否出现新的设备时间空档。
