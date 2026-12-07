# Qwen4 BS1 本轮收尾结论（2026-12-08）

本批候选、GPU2硬件计数器、冷启动精度、第三轮正式性能和独立新trace均已完成。**500 decode TPS仍未达到**。

## 正式性能与精度

用户指定的原生`vllm bench serve`：random、8192输入、1024输出、每轮40请求、BS1、range0、temperature0、ignore-eos、seed42、两次warmup。物理GPU2，原版容器vLLM0.33，W8A8 slimquant，原生learned MTP2、完整248320草稿词表、FULL decode图，HIP_GRAPH_ACCUMULATE_DISPATCH=0。只改插件；全部GPU实验串行。

| 测试 | decode TPS | mean TPOT（ms） | MTP平均接受长度 | 成功 |
|---|---:|---:|---:|---:|
| 前置基线 | 275.531 | 3.629351 | 2.678219 | 40/40 |
| 候选第1轮 | 291.450 | 3.431126 | 2.709692 | 40/40 |
| 候选第2轮 | 284.954 | 3.509336 | 2.639892 | 40/40 |
| 后置基线 | 270.946 | 3.690768 | 2.636100 | 40/40 |
| 清理代码、冷启动后第3轮 | 274.755 | 3.639611 | 2.574940 | 40/40 |

正式ABBA两轮基线合并 **273.220 TPS**，两轮候选合并 **288.165 TPS**，提升 **5.47%**。随后候选独立冷启动第3轮 **274.755 TPS**。三轮候选120请求按合并mean TPOT取倒数为 **283.552 TPS**，不能简单平均TPS。第三轮用于复现，不追加进ABBA配对收益。**本配置观测范围274.75–291.45 TPS，不能声称稳定290。** 第3轮接受长度2.574940，低于前两轮2.709692/2.639892，性能波动不能全部归因于kernel。没有受控的第3轮配对基线，不将三轮平均与ABBA基线之差宣称为新的因果收益。

每轮40/40成功，逐条核验8192/1024，errors为空，不剔除慢请求。decode TPS =1000/官方mean TPOT；每请求TPOT=(latency-TTFT)/(output_len-1)，排除prefill。官方output_throughput另含prefill墙钟，不拿它替代decode TPS。各轮输出与接受长度会变化；收益结论为本次对照下的结果，不宣称所有真实提示词固定提升。

清理后冷启动：smoke **10/10**；完整HumanEval **155/164（94.51%）**。评测temperature0、seed42、max_tokens4096、thinking关闭、客户端concurrency8（服务max_num_seqs1）、生成后代码提取并执行单测。预设门槛155，本次通过；达到门槛边缘，不是“精度完全不变”的证明，也没有借用历史158分冒称本次结果。

## 候选处置

| 候选 | 证据 | 处置 |
|---|---|---|
| QSA FP8派生操作数缓存 | 原生FP8仍为权威，写入后读取已量化字节，派生BF16 K和FP16 V；全部256编码、changed-input graph、非法slot、真实allocator/page-copy/大stride和整机对照 | 保留；HCU_QWEN4_QSA_PREDECODED=1，默认仍为0 |
| 草稿head投影+greedy融合 | 完整248320词表，原量化/dot4/scales/BF16边界，12种输入和NaN/Inf/ties通过；最优271.932→267.027µs；4warp方案338.424µs，8warp272.375µs | 组件最优仅省4.905µs，暂不生产接入，不报线上收益 |
| MoE机器指令调度 | 4组真实checkpoint banks、120组变体数值检查、完整链9轮反序对照；基线62.940µs，5种变体63.350–64.949µs | 全部不保留 |
| HC finish预发load改写 | 11份gfx938 ISA，包含4个split16变体；16个独立load已在首个VMEM wait前发出 | “load逐条串行等待”假设不成立；关闭仅据此重写的方案，未宣称HC无其他优化空间 |
| GPU2计数器补测 | hipprof memory + xprof + xcu导出，13类fixture | 已完成；是独立测量，不冒称在线逐层计数 |

此前A–H候选的数值、整机结果及关闭理由见`docs/qwen4_pending_candidates_results_20261207.md`。本轮没有无机制重跑FP8位转换、物理偏移预解析、旧BF16 LDS、旧HC融合、metadata组合或PDL移植。

## QSA实现边界与代价

每head/token原生FP8 K/V占512B，扩展后加BF16 K512B、FP16 V512B，共1536B。**QSA载荷为原来的3倍，并非整张卡显存变为3倍**。扩展被计入原生cache spec和allocator，页复用与整页copy保留派生值。原FP8写入、unit-scale守卫及舍入边界保留；不绕过量化，不将PV改为BF16。

限定gfx938、FP8、16query heads/2KV heads、D256和现有QSA profile；batch-invariant拒绝启用。不满足契约时明确报错，默认关闭仍走原布局。当前publisher是独立kernel，还没有声称已融合进真实生产者。缓存容量/更长上下文和多请求场景需另测，本轮验收范围为BS1/8K1K。

最终runtime审计实际主cache为`shape=[300,2,2128,1536]`、`stride=[72658432,1536,3072,1]`，effective block size2128。原生MTPSpeculator、MTP2、FP8主/索引cache、W8A8、async scheduling均确认；periodic模块列表为空、裁词表关闭。target/draft共享原BF16权重对象，target保持DecodeLMHeadMethod、draft用私有Int8DecodeLMHeadMethod；164组checkpoint参数采样逐位一致，head采样INT8与CPU round-to-even、scale一致。参数采样不能当全权重逐位比对。

## 当前GPU2硬件计数器

| 独立fixture | HBM GB/s | HBM工具峰值占比 | L2活跃度 | VALU活跃度 | MMOP活跃度 | 活跃wave/CU |
|---|---:|---:|---:|---:|---:|---:|
| moe_gate_m3 | 1385.1 | 52.02% | 87.84% | 34.02% | 0.00% | 19.37 |
| moe_down_m3 | 1055.5 | 39.64% | 78.80% | 49.01% | 0.00% | 27.02 |
| bf16_output_m3 | 991.6 | 37.25% | 81.60% | 11.30% | 4.94% | 6.85 |
| hc_down_m3 | 491.4 | 18.46% | 77.28% | 10.98% | 4.85% | 7.31 |
| hc_finish_m3 | 15.1 | 0.57% | 25.34% | 0.28% | 0.00% | 0.13 |
| hc_up_m3 | 522.1 | 19.61% | 73.79% | 21.21% | 2.32% | 6.05 |
| hc_combine_norm_m3 | 35.9 | 1.35% | 39.71% | 1.15% | 0.00% | 0.46 |
| qkv_conv_m3 | 1218.0 | 45.75% | 93.26% | 20.18% | 5.60% | 10.95 |
| gdn_update_m3 | 423.4 | 15.90% | 69.07% | 28.31% | 0.00% | 7.24 |
| draft_head_full_m1 | 1930.9 | 72.53% | 99.06% | 55.62% | 0.00% | 28.48 |
| qsa_sparse_m3 | 86.8 | 3.26% | 27.07% | 43.60% | 1.14% | 3.84 |
| qsa_predecoded_sparse_m3 | 382.8 | 14.38% | 64.28% | 20.56% | 2.40% | 4.35 |
| qsa_predecoded_publish_m3 | 2.3 | 0.08% | 22.64% | 0.23% | 0.00% | 0.25 |

统计方法：同一GPU2、相同当前插件；每组两次warmup、三次正式dispatch，正式call前外层1GiB flush，取各指标中位数。排除额外初始化；同名原FP8与派生缓存QSA分为两组，绝不混平均。hipprof与xprof分别采集，按调用顺序及grid/workgroup geometry核对，保留两轮各自时长。所有原始指标及单dispatch编号见`current-gpu2-counters.json`，表格见同名CSV。

HBM列来自hipprof原生`HBM Bandwidth Utilization`，本次反推工具分母约2662.4GB/s；不拿历史实测上限替换工具分母。L2/VALU/MMOP是硬件活跃度，**不等于有效模型FLOPS利用率**。MoE/head的向量INT8 dot4不计入MMOP，MMOP=0不是没计算。BF16小M矩阵padding会计入指令吞吐；有效2MNK另列GF/s。缺少独立校准的同精度、同指令峰值，`useful_peak_utilization_percent`明确为null，没有拿活跃度冒充MFU。xprof未提供的WaveDepWait和achieved occupancy等指标保持N/A。

采集范围：MoE采用真实checkpoint权重和历史保存的实际hidden，重新算路由；其余activation/KV为合成同shape。QSA沿用历史fixture物理stride并扩展，**不是当前线上新布局的实际stride证明**；线上cache另由runtime审计记录。profiler内部replay可能改变cache或递推状态，不能用这些时间算服务TPS。

## 新trace热点及瓶颈

trace：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/trace-research-20261208/serial-finish-092701/restored-service/trace/dp0_pp0_tp0_dcp0_ep0_rank0.1796695991696113509.pt.trace.json.gz`。
23040个kernel、72次hipGraphLaunch、stream分布{"0": 23040}，其中publisher 288次。以下按kernel累计时长排名；profiler有扰动，累计时长不当成干净step耗时，不凭graph次数硬推step数。

| Kernel | 调用数 | 累计占比 | 单次中位数（µs） |
|---|---:|---:|---:|
| joint_gate_ordered | 984 | 11.72% | 27.519 |
| joint_down_ordered | 984 | 7.15% | 16.799 |
| Cijk_Alik_Bljk_BBH_MT16x16x128… | 984 | 6.72% | 16.319 |
| hc_down_mfma | 1968 | 6.41% | 7.519 |
| qkv_conv | 720 | 5.91% | 19.039 |
| hc_up_mix_tiled | 2016 | 5.69% | 6.559 |
| packed_dense（完整词表draft head） | 48 | 5.16% | 250.721 |
| _gdn_mtp_update_kernel | 720 | 4.84% | 15.360 |
| _hc_combine_norm_kernel | 1992 | 4.63% | 5.439 |
| hc_down_finish | 1968 | 4.59% | 5.439 |
| _qsa_sparse_paged_gqa_splitk_kernel | 288 | 3.37% | 27.999 |
| screen | 24 | 2.95% | 286.801 |
| finish_router | 984 | 2.61% | 6.239 |
| router_project_quant | 984 | 2.55% | 6.079 |
| moe_pair_silu_quant | 1008 | 2.34% | 5.439 |
| moe_sum_shared | 984 | 2.30% | 5.439 |
| qkv_int8_splitk | 264 | 1.83% | 15.999 |
| void qsa_topk_variant<1024, false, false>(float const*, int const*, int*, int, int) | 264 | 1.79% | 15.199 |
| _gdn_mtp_gated_rmsnorm_kernel | 720 | 1.69% | 5.439 |
| quant_ba | 720 | 1.68% | 5.439 |

当前trace的kernel间隙总计7071.136µs，memcpy/memset覆盖4785.831µs，剩余2285.305µs，占窗口0.949%。18825/18825个间隙匹配到下一kernel的HIP API，API尚未进入的可确认下界为0.000µs。API提前返回只能证明工作已提交，不能唯一确定GPU依赖等待的原因。

按correlation划分，24组834-kernel图的kernel累计时长中位数7.990585ms，24组42-kernel图0.634043ms，24组38-kernel图0.531566ms，另有1104个单kernel correlation组。这些是图内kernel累计值，不能直接等同无profiler的完整decode步时。当前HC四类合计约21.32%，MoE gate/down合计约18.87%，BF16输出6.72%，QKV/conv5.91%，GDN update4.84%。QSA sparse由旧trace约7.12%降为当前3.37%；两份trace受输入与profiler影响，整机收益以正式bench为准。大词表packed head单列48次、250.721µs中位数、5.16%；24个小dense只有13.919µs中位数、0.15%，没有混为同一热点。

瓶颈是分散的：

1. **HC短依赖链和小grid**。finish只有4组、平均0.13活跃wave/CU，combine也仅约0.46；任务太小，HBM与算力百分比低不能解释成“有95%可直接利用的空余算力”。先前部分融合已负收益；新设计必须改变跨组归约/消费者契约，保留低维BF16及SiLU舍入，并重新验证。
2. **MoE的L2/访存指令与小M计算**。HBM未满但L2活跃度约88%/79%，向量dot4与访存交织；新调度开关均未改善。外存带宽一个百分比不足以唯一定位瓶颈，也没有新的证据支持几倍重复外存读取是主因。
3. **BF16输出小M padding与资源限制**。当前输出GEMM为M3/N2048/K4096，128组、256VGPR、理论occupancy20%，HBM约37%；硬件矩阵吞吐包含padding，不能等同有效3行算力。旧LDS/预取方案已失败，新方案应先证明改善真实小M完整链。
4. **完整词表草稿head已接近当前L2通路上限**。HBM约72.5%、L2约99%；greedy融合省略约0.5MB logits写入，相比约0.5GB权重读取很小，与只省4.9µs一致。
5. **QSA软件转换确是可改热点**。独立fixture中派生缓存将VALU活跃度43.60%降至20.56%，sparse kernel约51.68→24.48µs，但另有publisher约5.92µs和额外cache载荷。整机实测提升约5.47%，说明局部大幅提速不能按比例放大全模型。

最近提升有限的原因：剩余开销分散在多条小M链、权重访问、归约/依赖和真实MTP效率；本批除QSA外，候选要么组件收益很小，要么整链退步。按三轮合并283.552TPS，要达到500仍需TPOT再下降约 **43.3%**，不是叠加几个微秒级metadata/head改动就能填平。后续值得研究的是新的HC消费者融合、真正适配M3的BF16输出实现，以及解决请求代际/部分接受语义后的GDN状态物化；均不是本轮已验证收益。

## 证据与交付

- ABBA：`trace-research-20261208/qsa-predecoded-serving-085853`，四轮原始JSON、生成输出、命令、metrics和smoke保留。
- 收尾：`trace-research-20261208/serial-finish-092701`，所有probe、完整HumanEval、最终bench及服务配置保留。
- 当前GPU2 raw perf：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/trace-research-20261208/serial-finish-092701/hardware-counters/capture/44879_python3.12.perf`；同目录memory、analysis、manifest和命令保留。
- 独立新trace/RPC审计：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/trace-research-20261208/final-trace-095607`。
- 插件提交前的10笔历史bundle、工作区patch、4份源码及SHA：`trace-research-20261208/plugin-before-final-commits`。
- 测试工具、raw data和完整展开启动脚本均在仓库外；插件仅保留核心运行代码和本报告文档。vLLM源码未修改。
