# 12L full-feature residency-OFF


### 12L full-feature residency-OFF 最终结果 — 2026-11-25T09:11:00.247215+00:00

OFF起服、3次真实4k smoke、三档benchmark全部成功。与ON使用相同源码（修复提交d3d3a84）和全部模型、DSpark、SP、DeepEP、KV/host内存及connector配置。仅RESIDENCY/DEVICE/GATHER从1改为0；显式HISPARSE_EAGER=1保留ON的有效eager执行模式。配置差异：[config-diff.json](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/config-diff.json)。

每档1请求、concurrency1、真实prefill、1024输出、ignore_eos、temperature0、seed0、warmup0，与ON相同。DSpark保留launcher默认synthetic rejection/acceptance length5。

| 档位 | 实际输入 / 输出tokens | 成功 / 失败 | TTFT(s) | TPOT(ms/token) | 输出tok/s | 总tok/s | 请求耗时(s) |
|---|---|---|---|---|---|---|---|
| 4k | 4096 / 1024 | 1 / 0 | 1.669 | 17.481 | 52.372 | 261.859 | 19.553 |
| 32k | 32768 / 1024 | 1 / 0 | 12.499 | 17.683 | 33.475 | 1104.688 | 30.590 |
| 128k | 131070 / 1024 | 1 / 0 | 49.501 | 17.417 | 15.211 | 1962.193 | 67.320 |

### ON vs OFF TPOT

差值定义为 ON−OFF；百分比=(ON−OFF)/OFF×100%，正数表示本次测量中ON更慢。使用原始JSON未舍入的TPOT计算；每档均为单请求测量。三档ON/OFF实际输入及输出token数逐档相同；128k档两轮均记录131070输入tokens（CLI均请求131072，客户端做tokenizer realignment）。

| 档位 | ON TPOT(ms) | OFF TPOT(ms) | ON−OFF(ms) | ON相对OFF开销 |
|---|---|---|---|---|
| 4k | 21.947 | 17.481 | +4.466 | +25.55% |
| 32k | 24.915 | 17.683 | +7.233 | +40.90% |
| 128k | 28.527 | 17.417 | +11.110 | +63.78% |

- [4k OFF 原始JSON](/pod/workspace/nw_night/20261124_k31_anomaly/bench/nmz20-off-4k-real-20261125T090516Z.json)
- [32k OFF 原始JSON](/pod/workspace/nw_night/20261124_k31_anomaly/bench/nmz20-off-32k-real-20261125T090609Z.json)
- [128k OFF 原始JSON](/pod/workspace/nw_night/20261124_k31_anomaly/bench/nmz20-off-128k-real-20261125T090713Z.json)

机器可读对比：[on-off-tpot.json](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/on-off-tpot.json)。[精确启动命令](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/command.sh)、[完整服务日志](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/serve.log)、[启动证据](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/startup-evidence.txt)、[3次请求](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/three-requests-pass.json)、[配置](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/config.json)。

已清理服务并确认无VLLM/serve及KFD PID，8卡均恢复2MiB used、0%util。[清理记录](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/cleanup.json)、[GPU最终状态](/pod/workspace/wt_hisparse_nmz20/nmz20/results/full12-off-20261125T090201Z/gpu-after-final.txt)。未修改wheel/部署树，未做输出一致性/等价性调查。
