# HY4.1-Flash D8 共享专家 stream A/B

127 节点 DP8+EP8、DFly5、active=8、workers=64、GEMM hint=16，短回放参数完全一致，只切换 `VLLM_DISABLE_SHARED_EXPERTS_STREAM`。两轮都使用 `HIP_GRAPH_ACCUMULATE_DISPATCH=0`。

| 配置 | C | 请求 | 平均 TPOT | 输出 tok/s | 结论 |
|---|---:|---:|---:|---:|---|
| 关闭共享专家辅助流 | 128 | 160 | 约 9.42–9.48 ms | 约 5545–5573 | 基线 |
| 开启共享专家辅助流 | 128 | 160 | 11.144 ms | 4705.33 | 退化，放弃 |

开启辅助流时服务日志出现 `D8_SHARED_OVERLAP: aux stream issued`，但主路径 TPOT 增加约 1.7 ms，输出吞吐下降约 15%。因此当前 D8 图中共享专家与路由计算争抢资源，不能按 TP4 的共享专家重叠方案直接迁移。127 已恢复 `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` 并通过健康检查。
