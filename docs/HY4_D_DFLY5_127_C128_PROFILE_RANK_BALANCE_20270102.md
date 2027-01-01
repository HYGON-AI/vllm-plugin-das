# HY4.1-Flash D 端 C128 profile 诊断

## 环境

- 节点：127（pod2c2），DP8+EP8
- DFly：5 个草稿，合成接受率配置 4.4575
- KV：FP8 DSA，8 GiB KV 预算
- `HIP_GRAPH_ACCUMULATE_DISPATCH=0`
- profile 仅用于诊断，不能用于 TPOT 结论

## 观察结果

在 8 个 DP rank 上采集了相同 C128 短压测窗口。每个 rank 的关键 kernel 累计耗时如下，profile 统计会放大同步类耗时，因此只用于相对比较。

| rank | DeepGEMM decode | DSA sparse MLA | RMSNorm | DtoD copy | gate quant | NCCL generic |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 3794 ms | 2389 ms | 593 ms | 337 ms | 236 ms | 606 ms |
| 1 | 3807 ms | 2399 ms | 592 ms | 336 ms | 237 ms | 590 ms |
| 2 | 3729 ms | 2390 ms | 593 ms | 337 ms | 237 ms | 600 ms |
| 3 | 3873 ms | 2364 ms | 593 ms | 336 ms | 236 ms | 461 ms |
| 4 | 3819 ms | 2398 ms | 590 ms | 336 ms | 237 ms | 627 ms |
| 5 | 3782 ms | 2522 ms | 590 ms | 337 ms | 237 ms | 117 ms |
| 6 | 3852 ms | 2400 ms | 590 ms | 336 ms | 236 ms | 588 ms |
| 7 | 3834 ms | 2363 ms | 593 ms | 337 ms | 236 ms | 457 ms |

## 结论

1. DeepGEMM、RMSNorm、DtoD copy 和 gate quant 在 8 个 rank 之间基本一致。DeepGEMM 最大偏差约 3.9%，没有发现单卡专家负载导致的明显长尾。
2. DSA sparse MLA 的 rank5 累计值略高，约比最低值高 6.7%，需要在无 profiler 的正式压测中复核，当前不足以支持改变 EPLB 映射。
3. `ncclDevKernel_Generic_4` 的累计时间差异较大，这是 profiler 对异步通信和事件同步的放大效应，不能直接折算为线上 TPOT。不能据此单独关闭通信或重做专家映射。
4. `hipEventSynchronize` 在 rank2、rank3、rank4、rank5、rank6、rank7 的累计值明显不同，进一步说明这轮 profile 的同步计时不适合做性能排名。
5. 当前正式服务已恢复为无 profiler 配置。此前正式结果仍以 C16 的 6.583/6.588 ms 组和 C38 的 9.275/9.261 ms 组为准。

## 后续动作

- 保持 DP8+EP8 的静态 EPLB 映射不变，优先继续做无 profiler 的正式吞吐测试。
- 如要继续查 DSA，使用单独 kernel microbenchmark 或无 profiler 的 GPU Event 分段，不再用 `hipEventSynchronize` 的 profile 累计值做方案选择。
- 1M 正式数据仍需单独扩展 KV 预算后测试，不能用当前 8 GiB 配置推断。
