# HY4-Flash DFly5 127 节点 active-seq 扫描

日期为 2027-01-01。所有数据只来自 127 节点 `10.41.101.127`，16 张 96 GiB 卡，DP8+EP8，5 个草稿 token，合成接受率 69.15% 配置。服务使用 `HIP_GRAPH_ACCUMULATE_DISPATCH=0`，KV 预算为 8 GiB，避免 96 GiB 卡在长 KV 预算下 OOM。

## 结果

下面的 short benchmark 使用 fake-P 短请求，输出长度为 600 或 1200。它用于筛选 DFly 图的并发参数，不能替代客户长上下文 pdbench。

按 256K 客户单卡目标 110,000 TPM 折算，短压测的候选达成率为 `输出 tok/s ÷ 8 × 60 ÷ 110000`。因此 6.67 ms 档 C64 的 2,334.45 tok/s 约为 **15.92%**，10 ms 档 C128 的最佳热态 5,368.91 tok/s 约为 **36.61%**。这两个比例只用于当前 127 参数筛选，不能作为正式客户长上下文达成率。

| max-active | C | N | 输出长度 | mean TPOT | P90 TPOT | P99 TPOT | 输出 tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 64 | 200 | 1200 | 6.532 ms | 6.625 ms | 6.777 ms | 1,873.46 |
| 2 | 64 | 200 | 1200 | 6.503 ms | 6.625 ms | 6.730 ms | 2,334.45 |
| 2 | 128 | 200 | 1200 | 6.522 ms | 6.646 ms | 6.724 ms | 2,151.42 |
| 4 | 64 | 160 | 600 | 8.685 ms | 8.924 ms | 9.082 ms | 3,121.23 |
| 4 | 128 | 160 | 600 | 8.788 ms | 9.046 ms | 9.222 ms | 1,842.62 |
| 8 | 64 | 160 | 600 | 9.584 ms | 9.802 ms | 9.946 ms | 5,309.57 |
| 8 | 128 | 160 | 600 | 9.569 ms | 9.803 ms | 9.881 ms | 5,360.35 |
| 8 | 256 | 160 | 600 | 9.578 ms | 9.742 ms | 9.926 ms | 5,352.97 |

结论是 `max-active=2` 适合 6.67 ms 约束，`max-active=8` 在 10 ms 约束下的 C128 已接近吞吐饱和。C256 没有超过 C128，继续增加客户端并发只增加排队。

## 可复现配置

```bash
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export D8_ACTIVE=8
export D8_CAP=128
```

启动参数固定 `--max-num-seqs 8`，用 `--max-num-active-seqs` 控制实际活跃序列数。活跃序列上限已加入 `experiments/hy4_flash_trace_20261216/pdbench127/stage/serve_role.py`，避免通过手工改启动脚本造成不可复现的比较。

## 后续验证

1. 用客户 256K 和 1M pdbench 数据，在 C16、C32、C64、C128 上分别跑两轮。
2. 6.67 ms 档固定 `max-active=2`，10 ms 档固定 `max-active=8`，每档只保留单任务运行结果。
3. HiSparse 暂不接入 DFly5。当前 v0.33 适配明确拒绝 HiSparse 与 DFly 的组合，缺少 owner/stride 和 Graph 回放契约。NUMA 绑定此前在 127 的 A/B 中没有产生稳定收益，先不作为主线。

## Decode grid 复核

把 `DG_W4A8_MLS_DECODE_GRID` 从 128 改成 192 后，C128 的均值为 9.648 ms、输出 5,296.53 tok/s，低于 grid128 的已测 9.559 ms、5,368.91 tok/s。参数已回退到 128。回退后的两轮热态结果为 9.636 ms / 5,302.94 tok/s 和 9.719 ms / 5,269.00 tok/s，10 ms 均值约束仍通过，但存在约 1% 的热态波动。

## AITER 试验结论

在同一 127 服务上打开 `HCU_AITER_AR=1`、`AITER_AR_MAX_SIZE_MB=8` 后，AITER IPC all-reduce 额外占用启动显存，模型加载阶段出现显存不足，服务未进入健康状态。把 `--gpu-memory-utilization` 从 0.90 降到 0.88 仍不能稳定加载。AITER 已改为显式环境变量 `HY4_ENABLE_AITER_AR=1` 才启用，默认保持关闭。
