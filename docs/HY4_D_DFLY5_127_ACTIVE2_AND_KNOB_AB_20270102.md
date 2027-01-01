# HY4.1-Flash D 端 127 节点 active/knob 对照

日期：2027-01-02

## 运行条件

- 节点：127（pod2c2），96 GiB/HCU
- 模型：HY4.1-Flash INT4 per-channel
- 并行：DP8 + EP8
- DFly：5 个草稿，256K 桶，合成接受率目标约 69.15%
- 运行时：FULL_AND_PIECEWISE，异步调度，静态专家映射
- 采集环境：`HIP_GRAPH_ACCUMULATE_DISPATCH=0`
- 所有正式回放均 200/200 成功，无抢占

## active=2 正式回放

| 并发 | 轮次 | mean TPOT | 输出吞吐 | PC 命中率 | 接受率 |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 6.583 ms | 2070.02 tok/s | 99.909% | 69.20% |
| 16 | 2 | 6.588 ms | 2077.16 tok/s | 99.909% | 69.11% |
| 32 | 1 | 6.886 ms | 2108.59 tok/s | 99.909% | 69.16% |
| 32 | 2 | 6.867 ms | 2119.88 tok/s | 99.909% | 69.17% |
| 64 | 1 | 11.897 ms | 1047.93 tok/s | 97.045% | 69.20% |

C16 的 P99 TPOT 为 7.13/6.94 ms，客户文档的门槛定义是 mean TPOT，因此 C16 满足 6.67 ms 的均值口径。若后续改成 P99 门槛，需要另行下调并发，当前结果不能按 P99≤6.67 ms 解读。

因此，active=2 可以稳定提供一组满足 6.67 ms 平均 TPOT 的正式结果，当前最佳为 C16。它的吞吐低于 active=8 的 C32 结果，不能替代 10 ms 组。

## 10 ms 组选择

active=8、C32 的既有正式两轮结果为 8.965/8.967 ms，输出 2898.34/2899.48 tok/s，PC 命中率 99.909%，接受率 69.17%/69.21%。因此 10 ms 组继续使用 active=8、C32。

## 单变量负向实验

短回放仅用于快速筛选，不能作为客户正式数据。基准是 active=8、C128，mean TPOT 9.494 ms，输出 5487.79 tok/s。

| 修改 | mean TPOT | 输出吞吐 | 结论 |
|---|---:|---:|---|
| `HCU_HY4_FLASH_LL_GEMM_HINT=32` | 9.541 ms | 5479.02 tok/s | 退化，恢复 16 |
| `HCU_HY4_FLASH_LL_ACTIVATION_WORKERS=32` | 9.545 ms | 5459.86 tok/s | 退化，恢复 64 |
| `HCU_HY4_FLASH_LL_ACTIVATION_WORKERS=128` | 9.558 ms | 5454.48 tok/s | 退化，恢复 64 |
| D8 `DG_W4A8_MLS_DECODE_GRID=64` | 10.133 ms | 5164.35 tok/s | 明显退化，恢复 128 |
| NUMA 绑定全 0 | 9.564 ms | 5454.65 tok/s | 无收益，移除 |
| NUMA 绑定 0,0,0,0,1,1,1,1 | 9.521 ms | 5493.03 tok/s | 未超过基准，移除 |

127 当前已恢复到未绑定 NUMA、`GEMM_HINT=16`、`ACTIVATION_WORKERS=64`、`DG_W4A8_MLS_DECODE_GRID=128`、异步调度的稳定配置。

## 结论

1. 6.67 ms 门槛与高吞吐需要分开给出。当前正式可复现的 6.67 ms 组是 active=2、C16，约 2077 tok/s。
2. 10 ms 组仍由 active=8、C32 提供最高已验证吞吐，约 2899 tok/s。
3. 本轮尝试的线程、grid、GEMM hint 和 NUMA 绑定均未带来稳定收益，没有保留这些退化设置。
