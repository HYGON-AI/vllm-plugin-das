# HY4.1-Flash D8 async scheduling A/B

127 节点 DP8+EP8、DFly5、active=8、workers=64、GEMM hint=16，短回放 C128、160 请求、每请求 1200 输出 token。只切换 vLLM 的 async scheduling，其他环境和 Graph 配置保持不变。

| 配置 | 第 1 轮 TPOT / 输出 tok/s | 第 2 轮 TPOT / 输出 tok/s | 结论 |
|---|---:|---:|---|
| async scheduling 开启 | 约 9.42--9.48 ms / 5545--5573 | 既有热态区间 | 当前保留 |
| `--no-async-scheduling` | 9.569 ms / 5470 | 9.504 ms / 5523 | 没有超过 async，排除 |

关闭 async 没有形成稳定收益，127 已恢复 async scheduling。该短回放只用于调度开关筛选，不能替代正式 256K D-only 结果。
