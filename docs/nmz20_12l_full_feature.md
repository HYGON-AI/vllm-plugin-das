# nmz20 12L full-feature validation


## 12L full-feature 最终结果 — 2026-11-25T09:00:48.202849+00:00

**起服成功；连续3次真实4k请求 HTTP200 且输出非空；三档 benchmark 全部成功。GPU 已归还。**

修复提交 `d3d3a84`：DSpark 的 speculative state table 列视图可携带 stride7/8；native Conv1D 要求 stride1。插件仅在 stride 不为1时复制索引，长度为1的视图也保证 stride1。没有关闭特性。

实测配置：12层，TP4/DP2/EP8；DSpark launcher默认开启、7 speculative tokens、默认 synthetic rejection/acceptance length5；SP-MoE=1；DeepEP layered OPT=1/DEVELOP=1；HiSparse RESIDENCY/DEVICE/GATHER=1；GPU KV请求8GiB、4096blocks；native CPU offload8GiB（共享 mmap 每DP组8.59GB），HiSparse pinned host pool8GiB/worker；util0.60；MML200000；端口19044；setsid；MultiConnector 组合 native OffloadingConnector 和 HiSparse，未配置 DecodeBench。实际 GPU KV容量255520 tokens，host-backed decode 已在8个worker执行。

三次验收各4096输入/32输出，按DP0/DP1/DP0顺序连续执行，耗时4.262/3.206/2.896s。单档 benchmark 为1请求、concurrency1、输出1024、ignore_eos、warmup0；下表使用原始JSON值。

| 档位 | 实际输入 / 输出 tokens | 成功 / 失败 | TTFT(s) | TPOT(ms/token) | 输出 tok/s | 总 tok/s | 请求耗时(s) |
|---|---|---|---|---|---|---|---|
| 4k | 4096 / 1024 | 1 / 0 | 2.057 | 21.947 | 41.780 | 208.901 | 24.509 |
| 32k | 32768 / 1024 | 1 / 0 | 22.251 | 24.915 | 21.449 | 707.825 | 47.741 |
| 128k | 131070 / 1024 | 1 / 0 | 161.414 | 28.527 | 5.373 | 693.044 | 190.600 |

128k档CLI指定131072；bench客户端tokenizer realignment后，原始JSON最终记录131070输入tokens。本报告保留实际计数。DSpark指标按launcher默认synthetic接受配置测得。

- [4k benchmark JSON](/pod/workspace/nw_night/20261124_k31_anomaly/bench/nmz20-4k-real-20261125T085205Z.json)
- [32k benchmark JSON](/pod/workspace/nw_night/20261124_k31_anomaly/bench/nmz20-32k-real-20261125T085303Z.json)
- [128k benchmark JSON](/pod/workspace/nw_night/20261124_k31_anomaly/bench/nmz20-128k-real-20261125T085423Z.json)

验收证据：[acceptance.json](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/acceptance.json)、[3次请求](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/three-requests-pass.json)、[启动与路径证据](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/startup-evidence.txt)、[完整日志](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/serve.log)、[精确启动命令](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/command.sh)、[配置](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/config.json)。

清理：无VLLM/serve残留，无KFD PID，8张卡均恢复2MiB used、0%util。[GPU最终状态](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/gpu-after-final.txt)、[清理记录](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-20261125T084801Z/cleanup.json)。wheel与部署树均未修改，未push。

CPU最终回归：620 passed /18 skipped（hisparse + Kimi reference adapters）；日志 /pod/workspace/wt_hisparse_nmz20/nmz20/full12-final-cpu.log。
