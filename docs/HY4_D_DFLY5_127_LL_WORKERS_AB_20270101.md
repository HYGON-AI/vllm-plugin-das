# HY4.1-Flash D DP8/EP8 激活量化 workers A/B

测试节点为 127（gfx938，96 GiB/card），服务为 DP8+EP8、DFly5、FULL_AND_PIECEWISE，固定 `HIP_GRAPH_ACCUMULATE_DISPATCH=0`。客户端使用短 prompt 工程回放，160 个请求、并发 128、每请求 1200 个输出 token。该回放用于算子参数筛选，不能替代客户长上下文正式档。

基准组合是 `HCU_HY4_FLASH_LL_ACTIVATION_WORKERS=16`、`HCU_HY4_FLASH_LL_GEMM_HINT=16`。已有热态基线约为 9.569 ms 和 5360 tok/s。

| activation workers | GEMM hint | TPOT ms | 输出 tok/s | 结果 |
|---:|---:|---:|---:|---|
| 32 | 16 | 9.489 / 9.446 | 5499.7 / 5547.2 | 稳定提升 |
| 64 | 16 | 9.418 / 9.436 | 5573.1 / 5545.8 | 当前最优 |
| 128 | 16 | 9.510 | 5487.2 | 退化 |
| 64 | 32 | 9.548 | 5473.8 | 退化，停止 |

因此 127 当前保留 `activation workers=64`、`GEMM hint=16`。workers=64 相对 workers=16 的两轮均值约降低 0.142 ms，输出吞吐约提升 3.7%。后续正式指标仍需按客户脚本和真实 256K/1M 输入复测，不能把短回放百分比直接写成客户达成率。

恢复到 workers=64、hint=16 后，重启后的首轮 C128 受图重新编译影响为 9.584 ms，第二轮回到 9.480 ms、5518.1 tok/s，说明重启后的首轮不应作为热态成绩。恢复后的 C64 热态复测为 9.420 ms、5534.0 tok/s。当前服务保持 workers=64、GEMM hint=16。

在同一 workers=64、GEMM hint=16 配置下，active=2、C64、200 请求、每请求 1200 token 的补测为 TPOT 6.508 ms，P99 6.696 ms，输出吞吐 2327.35 tok/s。按 8 个 DP rank 折算为约 17,455 TPM/card，约为 110,000 TPM/card 目标的 15.9%。该结果满足平均 TPOT 6.67 ms 档，但 P99 略高于 6.67 ms，仍需按客户正式脚本确认尾延迟口径。

active=3 的补充筛选为 TPOT 8.798 ms、P99 9.060 ms、输出吞吐 2549.13 tok/s。它既未达到 6.67 ms，吞吐也低于 active=8，因此不纳入两个目标档位。

补充检查了 active=4。在 C64 下为 TPOT 8.685 ms、P99 9.082 ms、输出吞吐 3121.23 tok/s，在 C128 下为 TPOT 8.788 ms、P99 9.222 ms、输出吞吐 1842.62 tok/s。它没有达到 6.67 ms，且在相同短回放口径下明显低于 active=8 的输出吞吐，因此不作为 10 ms 档配置。active=4 的结果只用于并发曲线判断，不能替代客户正式长上下文数据。

active=2 下把 activation workers 从 64 降为 32 的补测为 TPOT 6.520 ms、P99 6.837 ms、输出吞吐 2322.20 tok/s，略差于 workers=64 的 6.508 ms 和 2327.35 tok/s，因此 6.67 ms 档仍使用 workers=64。

恢复 active=8 后的最新 C128 热态两轮为 9.552 ms / 5445.1 tok/s 和 9.448 ms / 5544.9 tok/s，波动约 1.8%，与此前热态区间一致，当前仍保留 active=8 作为 10 ms 档配置。

workers=64、active=8 下 GEMM hint=64 两轮为 9.484 ms / 5517.0 tok/s 和 9.449 ms / 5554.5 tok/s，没有超过 hint=16 的稳定结果，已恢复 hint=16。

当前 127 服务复核结果为运行中且健康，launch.json 中保持 `HCU_HY4_FLASH_LL_ACTIVATION_WORKERS=64`、`HCU_HY4_FLASH_LL_GEMM_HINT=16`、`HIP_GRAPH_ACCUMULATE_DISPATCH=0`。本文所有短回放均为工程筛选数据，TPM/card 只能按短回放输出速率折算，不能当作客户 256K/1M 正式达成率。

在服务恢复后的再次热态复核中，C128、160 请求、每请求 1200 输出 token 全部成功，TPOT 为 9.575 ms，P99 为 9.815 ms，输出速率为 5439.17 tok/s。该轮用于确认服务状态，不替换此前 9.418--9.436 ms 的最佳热态记录。
