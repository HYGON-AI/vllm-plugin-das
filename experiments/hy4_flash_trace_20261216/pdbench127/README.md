# HY4-Flash 独立角色实验，2026-12-16 夜间

本次在 pod2c2 这一台 16 卡机器上串行运行 P、D。基线服务代码来自 f23d076，候选方案在实验分支中单独保存。没有改动原始权重、客户请求体或计分代码。

## 运行和计分

- 定时器 chenhw5-hy4-pdbench-20261216.timer 在北京时间 2026-12-16 23:55 触发，对应 UTC 15:55。瞬态系统定时器重启机器后需要重建。仅当 hy-smi、pod 和设备进程连续两次检查均为空闲时启动。占用冲突写日志并等待核实。只向核实过启动时间、进程关系、容器与命令的自有服务发停止信号。
- 127 上控制目录为 /root/chenhw5-hy4-20261216，实验目录为 /model_copy/chenhw5_hy4_night_20261216。控制器日志 pdbench.log 在控制目录下。基线状态位于实验目录 base256k/{p,d} 和 base1m/{p,d} 的 status.json。依次执行 P 256K、P 1M、D 256K、D 1M。每组独立启动和计时，完成后另发诊断负载采集 trace，再释放服务。最后一组 D 保持在线。实验目录根的 STOP 为手动终止标志，base1m/d/NEXT 为交接至下一组的标志。
- 使用 hygon/Hy4-flash-Channel-INT4-w4a8。KV 为 fp8_ds_mla。P 为 TP1、PCP16、EP16、MegaMoE、40960。D 为 TP1、DP16、EP16、DeepEP LL，11 个序列，预填充预算从 72 改为 128，匹配传输容量。DFly5 模拟接受长度 4.5，目标 70%。两个端点各自提供独立推理，D 用本机 KV。服务内按完整 token 和缓存盐选取上一次副本，遇到拥塞或不适用的请求回到原路由，缓存命中由实际计数器计算。
- [客户协议](https://github.com/compute-dev/ai_infra_perf_prepare/blob/bfdf8cc4a9285767e6a4526280424a48aaf9b113/inference_bench/pd_single/PROTOCOL.zh.md) 和[客户端](https://github.com/compute-dev/ai_infra_perf_prepare/blob/bfdf8cc4a9285767e6a4526280424a48aaf9b113/inference_bench/pd_single/kit/pdbench.py)固定到 bfdf8cc。client024 的 vLLM 0.24.0 使用 CPU 平台。双方指向公共 tokenizer 三文件，原 W4A8 模板仅在 reasoning_effort 的可选分支有差异。两桶各抽查 c1、c8_r2 和 replay200 的样本，渲染文本和 token ID 一致。profile 的长度是设计值，回报以实际日志为准。
- 256K 和 1M 各自 prepare、doctor、run，并保存 result.json 和校验包。P 并发 1 到 8，D 为 1、2、4、6、8、10、12、16、20。每档两次，D 用原生选项 --stop-after-fail 0 跑完九档，避免按 6.67 ms 提前截断。D 预填后逐档重新访问。分母为实际占用 16 卡。P 以单卡输入和未命中输入 TPM 对照，D 以单卡输出 TPM 对照。
- 客户原始成绩在 base*/kit_*/out/{p,d}_only/result.json。report_internal.py 另列严格 TTFT < 7000 ms 和 TPOT ≤ 25 ms 下的参考档位。每个角色每个桶在 cc 下使用全新编译缓存目录，已有目录会中止启动。冷启动声明核对 cold.json、实际编译路径和启动前文件列表。离线配置自检不声明冷启动和独占。测试使用自量化权重与模拟接受率，不能作为原始 FP8 的正式送测数据。失败和未检查的项保留在报告中。

## 主机调度

每组正式运行和诊断分别启动低优先级 CPU 采样器，按容器、服务父子关系、进程出生时间确定范围。只记录本次服务的主线程运行时间、可运行队列等待和采样时所在 CPU。常规间隔 500 ms，诊断阶段 25 ms。host_report.py 读取 *.host.csv。CPU 等待调度与设备等待、Gloo 阻塞分开解释，采样 CPU 变化仅为迁移次数的下界。

## 已有 trace 的重新分析

trace_recheck.csv 和 trace_gaps.json 的单位为毫秒，除注明调用次数和微秒字段外，均取采集窗口内每卡累计值的均值。设备事件跨 stream 合并后统计大于等于 1 ms 的空隙。多条流的算子时间可能重叠，不能相加推算提速。旧采样来自先前内部负载，与新客户工具的档位不同。

- 旧 joint_d 的 DP0 全窗口，MLA 为 62.57 ms，BF16 Fill 为 42.82 ms。后续 256K 单 D 的 d256 与 d256_opt03c176 中，BF16 Fill 从 39.51 降到 0.17 ms，MLA 从 83.39 降到 53.02 ms。两次的步长分别为每卡 60、66 行，不能当成等形状单算子对比。
- P 的 256K 和 1M 窗口中，GPU 执行标注之外的长空隙分别为 1098.87 和 540.35 ms。256K 有一次约 873 ms 的空隙，跨过一次空调度。两次相邻写入内核之间的空隙合计分别为 64.84 和 169.18 ms。需区分 CPU 整理长 token 与请求到达间隔。1M 还需复核长序列 MQA 的输入形状。
- D 256K 优化后 5 步中，长空隙平均 100.24 ms，与 Gloo 重叠 88.30 ms。sync_skew.csv 按同机 16 卡的第一段 Gloo 到最后一段 Gloo 对齐，第 2 至 5 步最早和最晚到达相差 25.77 至 27.33 ms，最后一张卡到达后全组收尾约 3.49 至 4.07 ms。等待和传输可能重叠。优先检查晚到原因，再评估同机元数据通信。该结果受 profiler 和主机负载影响。

## 参考和复查

[vLLM AMD IndexPool](https://github.com/vllm-project/vllm/blob/39507ffb479aedcf22969054ac34ab4a63722d37/vllm/models/hy_v4_flash/amd/indexpool_prepare.py) 将运行时大小排除在专门化之外。[SGLang iHC](https://github.com/sgl-project/sglang/blob/2abe3d0679338ca2ce81f722ad8ec0580c2093c2/python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py) 区分小批次和大批次，具体实现受硬件限制。采用本机实测的 iHC 分档。[HYGON d7b61c](https://github.com/HYGON-AI/vllm-plugin-das/commit/d7b61c514ddf3be407d6f02fe775b37eea20a745) 的 D576 MLS 路径和本次 Flash 的 paged FP8 路径有差异，详见上一级目录 mls/README.md。

分析脚本依赖已有的 16 卡原始压缩文件，测试控制器时不调用设备。部署脚本仅适用于本次预备完成的专用目录，依赖原项目中的服务脚本和校验记录。

```bash
python3 -B check_control.py
python3 -B check_cold.py
python3 -B check_candidates.py
python3 -B inspect_trace.py "$T"
python3 -B trace_gaps.py "$T"/{p256_v2,p1m_v2,d256_opt03c176,d1m_opt03c176,d256}/trace
python3 -B sync_skew.py "$T"/{d256_opt03c176,d1m_opt03c176,d256}/trace
```

## 单独启用的候选

- HCU_HY4_FLASH_P_PACKED_IDS=1 仅在 PCP16、TP1、DP1 的 Flash 文本预填充中选择。沿用原 UVA 池和写入顺序，只将足够长的合法 token 列表压成 int32 再复制。其他类型、负数或不支持的缓冲池走原逻辑。普通 CPU 上使用 127 的 Core 方法和模拟缓冲池，8 × 105985 的中位数为 15.44 和 7.91 ms，2 × 309249 为 10.79 和 5.36 ms。需实际服务对比。
- HCU_HY4_FLASH_DP_METADATA_SHM=1 在 D 的原有 native1536 执行函数内部使用 Adapter 现有共享内存传输，仅替换一个同机 7 × 16 的 CPU int32 SUM，保留全部调度字段和空行掩码。启动协商不通过时统一使用原生路径。传输异常由 Adapter 终止本轮。关闭开关后重启即可回退。127 的 CPU 动态库在匿名映射上通过 16 线程、64 轮、每轮 112 个 int32 的结果校验，尚未验证多进程与 GPU 组合。
- 上述开关在第一轮基线中均关闭。以新采样的实际形状判断是否测试单项。用 check_candidates.py 验证启停和隔离条件，check_transport.py 接受 Adapter 的 features/cpu_metadata.py 文件路径。服务端试验需同时核实日志和新 trace。

## 隔离的对照试验

variants.sh 从 f23d076 构建单独的 Adapter 目录，只放入 2f183ee 中与本轮试验有关的文件和 PCP 注册改动。原工作树、已运行的进程和模型目录均不被修改。保留原仓库内指向同目录树的 MiniMax 链接，验证目标文件和内容。实验启动前逐个核对 388 个文件及 PYTHONPATH。未加载静态 EPLB 映射或替换其他模型实现。

run_candidate.py 默认只校验配置。ppacked 比较长输入整理，pcompact 只比较 1M 长输入 MQA，ddpshm 对照 DP 元数据传输，dpacked 比较 D 的本机灌缓存，dsplit 仅在确有每卡 66 行 H32 的采样中考虑。每次选择一项，保持其余开关关闭。加 --start 才启动，要求相应基线结果已存在、时间窗口有效、控制器互斥锁可用和节点已交接。实验目录 trial_方案_分桶，复用相同的客户压测入口和独立空缓存策略。实际优化收益必须根据目标算子是否执行和同档两轮数据判断。

## 首轮恢复记录

23:55:08 启动的单 P 256K 服务在 00:09:39 就绪。编排器处理冷启动文件名时出现 PosixPath 与字符串拼接错误，尚未执行客户发压就已进入下一组。修复并补测有 cold.json 时的四份清单。失败目录保留为 base256k/p_failed_manifest。resume_after_p.py 仅适用于此次未发压的失败，在 1M 的测量与采样都返回且服务开始自行退出之后才接管剩余队列，先独立冷启动补跑 P 256K，再测 D 的两个桶。接管前日志为 pdbench.log，接管后为 recover.log。保留原始控制器和顺序检查。

## 12 月 17 日凌晨的前端对照实验

1M 单 P 并发 4 时，服务端一个线程在 21 秒里占用 20.89 CPU 秒，主线程 4.53 CPU 秒。vLLM 0.33 的 renderer 默认 1 个工作线程。用容器内同一份 HF tokenizer 对每桶 12 条原始请求做独立 CPU 对照。render_bench.py 调用原有模板和分词，保持每个线程独立的 tokenizer 副本，逐条比对所有 ID。两桶 ID 均相同。1M 的 1/2/4 线程每秒分别完成 1.323、2.723、4.475 条，256K 分别为 5.869、10.461、17.545 条。原始输出在 render1m.jsonl 和 render256k.jsonl。此处没有运行 GPU 推理，吞吐只表示前端处理能力。低优先级 CPU 检查与单 P 1M 约 c4～c6 的扫描有时间重叠，未发送 HTTP 请求。若波动超限，应单独复测。

使用 build_render_stage.py 生成独立的 render_stage 目录，与 render_stage.json 的哈希逐项比对。prender 和 drender 用原适配器，启动参数只新增 --renderer-num-workers 4。对照前保留基线入口及专属锁。P、D 均已在 127 容器用 --check-only 检查 CLI 和配置。pcompact 使用该目录，仅恢复经过验证的 compact 开关，不混入多线程改动。控制器和手工实验共用原目录中的 handover.py 和 kit.lock。只在这一轮预约内使用。

request_breakdown.py 的客户端时间只覆盖正式请求。服务端时间来自每轮前后指标差，包含预热。服务端 TTFT 减去排队及 prefill 的剩余时间还包含模板处理、分词、进程间传输等环节，不能全部归入分词。单 token 输出可能在抓取运行中请求数前已完成，诊断用返回首 token 数的增量来检测预热结束。计分与诊断严格分离。

### 分段分词候选 psegment

适用范围只包括本次隔离服务端里的 Hy4-Flash 纯文本、长输入、只返回 token ID 的请求。HF 库、序列化词表及分词配置都要与验证版相同。没有跨请求缓存，不对原提示做截断或填充，也不改变客户的工具、请求和 KV 命中统计。

tokenizer.json 的第一层隔离每组一至三个数字。选择数字后紧跟 ASCII 空格的位置，在空格前切开。数字序列在这里确定结束，已验证的 added tokens 均不含空格且不吸收左右空白，无归一化、无额外加前缀空格。只合并 token ID，不输出 offset。模型目录、版本、后端配置、提示类型不符合前提时不启用。库或词表变更后需要重新评审。正式启用时还保留第一条长请求对照，运行日志须出现 HY4 segmented prompt IDs verified。

- parallel_encode.py 先离线验证边界，含 837 条测试，测 8 个 Rayon 线程的 encode_batch_fast。原始结果在 encode8.jsonl。
- parallel_chat.py 使用有界 8 线程池，禁用嵌套 Rayon。在原有聊天模板渲染结束后处理完整的文本，所有请求独立。check_chat.py 验证两个桶各十条长请求、串并行一致性和回退条件。check_vllm_chat.py 经过容器内的 vLLM 模板入口检查另一个并发的两条样本。chat_cpu.jsonl、chat_vllm_checks.txt 保存原始记录。所有这些耗时是离线 CPU 对照。
- segment_bin 目录下包含 parallel_encode.py、parallel_chat.py 和名为 vllm 的 segment_vllm 可执行入口，哈希见 segment_bin.json。psegment 只有单 P 实验启用，运行前重新核对可执行入口，基线、D 和用户目录中的主代码都不变。
- paired_stats.py 只读已完成的 16 份 trace，写到独立 trace_check 目录。按卡均值报告，各 kernel 时间可能重叠。统计空隙时取各流时间区间的并集。

## 256K 单 P 短尾批次修复

12 月 17 日 01:30，原基线完成并发 1 至 6 共 960 条。并发 7 预热期间，两个进程报 VMFault，客户端失去连接，后续未产生完整 result.json，不能把前六档当整组基线。原始记录在 base256k/p/services/p16/server.log，客户脚本和客户端未改动。

- 调度记录有两条输入 103572、已缓存 103424 的请求，各剩 148 token。KV 占用约 4.47%，无抢占。
- 两个进程的第一份驱动记录都出现 triton_poi_fused_dynamic_scaled_int8_quant_mul_sigmoid_0。编译缓存显示该段读取 attention 的输出，计算 out 乘 sigmoid(gate)。两份记录均显示第二个指针没有对应的分配记录。元素总量 524288 等于 32 行乘 16384 列，符合分段图补齐后的规模。工作进程异常发生在客户端零成功导致工具报除零之前。
- 直接返回的注意力输出来自图外的动态分配，分段回放的后续消费者要求输入位置保持不变。f610f2e2 在此模式切回由调用方分配的原路径，保留原本的 MLA 和 MegaMoE。尚需完整回放检查稳定性。修复没有把握解决所有可能的 VMFault。
- make_fix.sh 将 f23d076 与该修复组合，校验实际加载模块，127 上 12 项 CPU 合同测试结果见 attention_cpu_tests.txt。pfix 使用原参数单独测试。此后的 P 参数实验都保留这个修复，ppacked 和 pcompact 另通过 make_combined.sh 保留已隔离的实验代码。D 的加载方式不变。

## 单 D 实际 KV 预填的重复编译

12 月 17 日 02:04，仅更新下一次冷启动的 D 入口，已经运行的 base256k/d 仍使用旧版 fcc59f2 中的 stage/d.py。该轮 01:47:47 就绪，02:04:26 首批预热还没完成，私有 Triton 目录中已有 202 个 _topk_live_scores.ttir。单 D 每批最多调度 128 个 token，随 KV 长度增长，IndexPool 使用的宽度和行跨度不断变化。

下一次启动沿用 P 已有的 prepare_dynamic_indexpool.py，只将 _owned_logits_mask、_topk_live_scores、_indexpool_top511_output 的动态宽度和行跨度改为运行时参数。保留分块大小和固定步长，校验两个原文件与加载器指纹，在本次服务专用 PYTHONPATH 中生成覆盖文件，并保存 dynamic_indexpool.json。没有修改 vLLM 客户端、请求、分词文件、DP 路由、KV 预填或接受率。

127 容器 CPU 检查通过，10 种宽度包括对齐和未对齐情形，结果逐位一致。模拟 1275 种宽度的 Triton 编译键，每个内核从 1275 个降到 1 个，另完成 gfx938 离线编译。记录见 checks/dyn_index/index_test.log 与 checks/dyn_d_cli.log。实际冷启动和预填时间须另计，同一桶下复测才可认定收益。

## 识别 CPU 图提交与跨卡等待

dp_arrivals.py 对齐单机 16 份 Torch trace，按相邻 CPU execute_context 标注划分，比较前一步 host hipGraphLaunch 进入和返回、最后一个 DeepEP kernel 结束、后续五次草稿注意力调用与当步 Gloo 首次收发。没有匹配到足够的事件时相应栏留空。多卡 DeepEP 计数不齐时不比较其结束时刻。dp_arrivals.csv 记录三份此前内部负载的跨卡差值，时间单位为 ms。

- d256_opt03c176 第 2 至 5 步，Gloo 最先和最后出现相差 25.77 至 27.33 ms。上一步进入 hipGraphLaunch 的时间分散在 1.24 至 2.77 ms 内，返回时间却分散到 18.80 至 22.50 ms。最后一次 DeepEP kernel 完成时间分散不到 0.05 ms。观察到的主要偏差出现在主机提交返回和后续草稿阶段。到齐后的收尾区间为 3.49 至 4.07 ms，其中仍包括协议与调度开销。
- CPU API 时长与 GPU 执行重叠，系统采样也可能增加图回放开销。这些量不能相加推算收益。需要在新负载不打开 profiler 的计分结果中验证收益。历史试验仅把 D 草稿从图切到 eager，短测 TPOT 136.31 降到 134.43 ms，早于主要优化，不足以确定现在的优劣。

## 客户档位与目标的并发约束

每个 endpoint 实际使用 16 卡。设计长度、设计共享前缀、无失败、固定输出时，目标请求吞吐为 单卡目标 TPM × 16 ÷ 每请求对应 token 数 ÷ 60。P 同时满足输入和未命中输入两项，取所需吞吐的较大值。客户端在途请求不超过 C，则平均端到端时长不超过 C ÷ 实际 RPS，因而达标需要满足下表的必要条件。时间内含 TTFT，D 的 TPOT 上界暂按首 token 时间为零估算。实际有首 token 等待、启动和收尾时要求更高。

| 桶 | P 所需 RPS | P 并发 8 时允许的平均总时长 | D 所需 RPS | D 并发 20 时允许的平均总时长 | D 最宽松的平均 TPOT 上界 |
|---|---:|---:|---:|---:|---:|
| 256K | 23.405 | 341.8 ms | 34.591 | 578.2 ms | 0.683 ms |
| 1M | 4.608 | 1736.0 ms | 22.901 | 873.3 ms | 1.670 ms |

此表是容量反推，不计入客户成绩。分词后输入长度、实际命中率和各轮时长以 kit 输出为准。256K 的 848 和 1M 的 524 固定输出下，TPOT 上界分别按平均总时长除以 847 和 523 计算。仅通过 25 ms 的内部延迟线并不能保证单卡吞吐达标。要测更高并发，须由测试协议支持更大的回放集，不能篡改请求或减少物理卡数分母。

d_meters.py 读取单 D 客户端保存的 server_metrics 前后快照与对应的客户端 JSON。每行同时列出客户端正式请求、包含预热的服务端请求、DP 副本分配、实际前缀命中、KV 重算、抢占和模拟草稿接受率。每请求分配到哪个 DP 副本与 MoE 专家分布是两个维度，不能用请求计数推断专家过载。

## 单 D 草稿图对照准备

graph_policy.py 从已核对的 eager 草稿入口中只移除 --eager-dfly-draft。这样恢复服务的 DFly 草稿图配置，原目标模型图保持开启。build_dgraph_stage.py 在独立目录 graph_stage 生成入口，校验清单 graph_stage.json。对照保持 DP16、EP16、DeepEP LL、目标 70% 和 DFly5 不变。新 D 入口都使用运行时 IndexPool 宽度。只有在明确选择 dgraph 的独立冷启动时启用。

127 的 checks/graph_d_cli/cli_check/cli_checks/d16/checked_config_summary.json 配置检查通过。主模型与草稿的 enforce_eager 均为 false，命令逐项核对，差异为草稿策略和独立编译路径。检查结束时运行时报告 SharedSignalPool 警告，既有的 --check-only 也出现同一警告。此项仅验证参数可用，实际图捕获、GPU 稳定性和性能待测。

## 单 D 第一次遇到相同前缀、不同后缀的请求

这版 vLLM 的 CacheConfig.prefix_cache_retention_interval 默认为 0。第一次只保存滑窗回放所需的尾部。第一次换后缀时，完整注意力组可能命中较长前缀，滑窗组没有这段前缀的检查点，协调器取各组共同可用的长度。这一轮填充时才额外保留共享边界。再换后缀时就可以使用这个边界。256K 灌缓存时，02:50:40 共命中 206848 个 token，到 02:51:41 已有 503296 个，相差 3 × 98816。滚动计数只表示服务端观察值。

check_retention.py 在 127 容器读每桶回放集第 1、17、33 条，按聊天模板分词，在无容量限制的模拟页池里直接运行已安装的 SlidingWindowManager.reachable_block_mask 和 find_longest_cache_hit。模拟没有检查内存压力或淘汰。retention_cpu.jsonl 包含原始结果。256K 三条实际共享 98846 个 token，1M 三条实际共享 288812 个 token。分块 256，滑窗 512。

| 桶 | 首次换后缀，默认 | 首次换后缀，每 8192 一次 | 再次换后缀，两种配置 | 同请求回放，两种配置 |
|---|---:|---:|---:|---:|
| 256K | 0 | 98304 | 98816 | 103424 |
| 1M | 0 | 286720 | 288768 | 306432 |

只在独立试验 dretain 中添加 --prefix-cache-retention-interval 8192。原有两组的启动命令和客户请求保持不变。该参数的主要预期是缩短灌缓存时间，还需检查正式回放的实际命中、抢占与 C5。它会使用更多滑窗页，CPU 计算结果不代表实际增益。

## 256K 单 D 的两次异常回放

客户工具完成 9 档，每档两轮，共 1680 条零失败。并发 20 时平均 1.414 RPS、14.851 ms、单卡输出 4495.84 TPM，模拟接受率 69.965%。原工具 6.67 ms 线无通过档。内部 25 ms 线各档均通过，最高测试档 20 未测到吞吐拐点。C5 和 C9 失败，最大 QPM 波动 8.83%。结果用于内部分析。

- 比较 c10_r1 与 c10_r2 的服务端增量，DP2 少 1 条，DP15 多 1 条。DP15 未命中数从 466 到 5167，DP2 从 1117 到 1024，合计多算 4608。c16_r1 相比 c16_r2 也多算 4608。两次正式命中率分别为 99.8657% 和 99.8818%。快照含预热。请求分布支持换副本的推断，不能证明每一条请求的因果链。
- 原本只要异步快照有排队就回退到普通轮询。新 droute 单独尝试在 KV 使用率不超过 50%、排队不超过两条、运行加等待以及真实在途数都小于 11 时保持已有副本。仍由原生方法处理请求分派、统计、取消和显式 rank，KV 是否命中由服务端判断。超过阈值使用原生选择。check_affinity.py 用实际 vLLM 0.33 源码中的选路方法检查十组边界、200 条模拟回放、salt 隔离和重定向。尚未实测，未改变此前基线或正在执行的 1M。
- 诊断采样单独运行，16 卡均抓到五步。每卡累计窗口约 392 ms，跨流合并后大于等于 1 ms 的间隙累计 73.2 ms，其中约 70.2 ms 与 Gloo 时间重合。第 5 步 DP8 晚到，最早和最晚差 46.68 ms，全部到齐后仅 2.95 ms。上一步最后一个 DeepEP kernel 的结束分布约 0.008 ms，主机草稿最后一次注意力调用结束分布达 31.6 ms。主机采样表明此处 DP8 有线程迁移，等待 CPU 调度的时间很少。需用草稿图单因素实验确认是否改善，不能把 Gloo 重叠时间全计成可消除的通信开销。

## 复核结果

在已归档的每组目录中放入 result.json、latency.csv，D 另放 d_meters.py 生成的 dp_work.csv。可选放入 paired_stats.py 的 breakdown.json、operators.csv 和单个 rank 采样。运行 python3 -B report_roles.py 归档目录 输出同名 xlsx 和 zip。每个有完整结果的档位按客户原始 tiers 展示。内部 25 ms 选档单独换算，未通过与未完成的测试保留说明。

## 1M 单 D 完成和采样边界

- 200 条填充阶段耗时 5451.54 秒。所有正式档位各重复两次，1680 成功，零失败。单 D 正式回放前缀命中率在 99.98% 左右，无抢占。并发 20 的两轮合计 400 条，平均 TPOT 17.15 ms，单卡输出 2939 TPM。符合内部 25 ms，未达 45000 单卡输出 TPM。外部工具未选出符合 6.67 ms 的档位，C9 重复性也未通过。按原样保留。
- 原始窗口包含不同的起止步。DP9 比 DP0 早抓了一步，DP2、DP3 又各多出部分空转或工作步。在 DP9 没有记录的下一步，DP0 的 Gloo 等待约 2.35 秒。不能把这段当作常规性能缺口。align_deep_ep.py 按每卡每 41 次 combine 的最后完成时间聚类，容许 200 微秒偏差，要求区间内 41 次 dispatch 和 41 次 combine 均存在。1M 共 4 个卡数齐全的边界，3 个相邻完整区间，256K 共 5 个边界和 4 个区间。样本短，不给出稳定性归因。
- 1M 同步窗口的每步均值为 73.67 ms，长空隙 10.01 ms，Gloo 重合 7.89 ms。256K 对应为 80.73、17.41 和 16.82 ms。长窗口归一后的每步 MLA 均约 1.85 ms，BF16 填充均低于 0.02 ms。只有这次采样可作上述比较，不能解释所有并发的吞吐差距。

## 单 D 长输入分词对照准备

1M 并发 20 共两轮。每轮回放前缀命中约 99.9804%，每条平均重算约 60 个输入 token，服务调度排队均不足 0.05 ms。客户端 TTFT 却为 3844 和 4089 ms。独立的 re-touch 每秒完成约 1.65 条，接近生成 524 个 token 时的 1.50 条。需验证服务的长输入处理是否也在限制 D 的正式吞吐。build_dsegment.py 复制原单 D 的本地路由、动态 IndexPool 和客户配置，仅启用与单 P 同源的分段 tokenizer。dsegment_stage.json 固定使用文件。用 run_candidate.py dsegment 1m 检查启动配置，带 --start 才实际启动。必须先确认单 P 的 token 一致性和服务表现。未启用时不会打补丁。

## 实际在线分词路径更正

08:17 启动的 segment_psegment_1m 为模板分词实验。最早的离线检查给 safe_apply_chat_template 传 tokenize=True，但安装的 vLLM 0.33 在 OnlineRenderer.preprocess_chat 里为该模型传入 False。原来检查的代码路径没有在服务端命中。该次保留为图修复后、分词并行度环境变量为 false 的单 P 1M 对照。后续不再使用 psegment 或 dsegment 方案。

parallel_prompt.py 在 HfRenderer 初始绑定异步方法之前接入 _tokenize_prompt。只有严格匹配本次分词器校验、版本及调用参数的长文本才并行分词。包括截断、补齐、返回 offset 及额外特殊符号等情况会保留原方法。首个长输入计算完整 ID 列表并和 vLLM 原实现逐个对照，后续请求不缓存结果。客户请求、模板、工具和模型均保持原样。check_render_path.py 使用 OnlineRenderer.preprocess_chat 和 ChatCompletionRequest，检查两个桶的 P 输入及 D 回放，比较除到达时间之外的完整引擎输入。renderer_path_check.txt 保留单进程离线输出，不能作为服务加速数据。

127 上 bench5 的 after_renderer.py 接收原模板实验未启用且已正常退出的情况。旧控制器会报告 no segment activation。验证工作区状态、全局 STOP、独占锁和 16 卡使用情况后，重新测试 segment_pencode_256k 和 segment_pencode_1m。测后保留最后服务等待下一次交接。对外报告应检查 prompt_activation.json，未验证的实验不记作分词优化。D 将使用独立 dencode 入口保留原先的 KV 路由。

## 最高并发与目标差距

capacity_view.py 读取归档的最高实测并发档。假设每个请求的长度与命中率保持不变，所需倍率取该档各项吞吐达成比例中最小值的倒数。所需 RPS 为该档实测 RPS 乘此倍率。按同时在途请求不超过 C 计算，平均客户端耗时必须不高于 C / 所需 RPS 秒。对 D 另假设 TTFT 为零、每次输出恰好 L 个 token，得出 TPOT 理想上限为该耗时除以 L−1。该上限只描述既定负载和并发下满足吞吐要求的必要条件，不能作为客户给出的延迟 SLA。

本版客户工具配套数据集的 P 上限为 8，D 上限为 20。D 以实际 16 卡作分母时，256K 的 848 个输出 token 对应约 34.59 RPS、平均总时长上限 578 ms。1M 的 524 个输出 token 对应约 22.90 RPS、873 ms。即使 TTFT 为零，TPOT 也分别需要在约 0.683 和 1.670 ms 以内。这里不外推硬件能力，也不把内部通过 25 ms 当作达到客户单卡吞吐目标。

报告的在线分词对比只比较同桶、同角色、同并发的完整档位。保留每轮原始结果、命中、两轮 RPS 低值及高值和所有自检信息。服务端预填时间和 TTFT 余量包含预热。余量还包括队列及预填之外的其他处理，不能作为分词独占时间。运行 python3 -B check_capacity_view.py 可离线核验推算和匹配方式。

## 正式版与 Flash 的单 P 观察

compare_profiles.py --cards 16 接收多个客户工具格式的单 P result.json，按并发合并每档汇总。每请求输入量从 input_tpm / qpm 换算。未命中输入量直接使用工具逐轮计算再聚合的 uncached_input_tpm。只输出汇总字段。三个 profile 对应不同负载和吞吐门槛，不按它们的 RPS 比率推断同负载加速。另有直接提交 token ID 的诊断，与 chat 请求分开保留。

同机 16 卡的正式版启动配置可参考 PCP16、EP16、TP1、40,960、MegaMoE、4 个 renderer worker 和关闭异步调度。其运行日志可确认 iHC 4/4 和静态 R16 权重路由映射融合。Flash 的两阶段 iHC 也使用 4 warps。正式版 256 个逻辑专家、272 个物理槽、77 层专家映射与 Flash 512 个逻辑专家、41 层专家不兼容。离线校准必须按模型和角色生成。正式版的 PCP producer 调度器只支持单 token，客户工具的 8-token 自检无法直接套用。保留原始客户自检与模型所属请求路径。

## 单 P 的跨卡抵达时差与分段图实验

prefill_steps.py 接收一轮 16 个 rank 的 trace 目录，匹配主 stream 的完整预填批次。p_arrivals.py 接收同一目录和目标 CSV，用通信序号、消息长度与类型匹配 16 卡的 collective。MegaMoE 按单轮内的层次顺序匹配。只有相同时基和完整对齐的数据可以计算。before_last_cpu_us 表示各卡 kernel 执行期间、最后一个参与者调用 HIP 前的平均时间。这个时间与其他流可能重叠，不能加总为端到端可消除的开销。

256K 分词实验后的 5 个诊断批次里，545 次 AllGather 的各卡平均时长之和为 569.64 ms，其中 457.21 ms 在最后一张卡提交调用前。图回放可能降低各卡 CPU 提交时差，但还没有测出收益。原先的 PIECEWISE 只覆盖到 64，单条新增 4,729 个 token 时 PCP16 局部上限已达 296。pwide 与 pwideencode 分别对应 pfix 与 pencode 的服务，其余配置保持一致，客户工具不变。

用 check_p_graph.py 加已安装的 pcp_manager.py 和 checked_p.json 执行 CPU 对照。522 个分片形状与 PCPManager 结果一致，515 条代表样例的额外补齐小于 4%。未覆盖任意尾块。127 实际 vLLM 参数检查通过，尚需确认设备上图捕获、回放、输出和性能。build_pgraph_stage.py 生成独立启动目录及文件哈希，控制器逐项比对，原启动目录保持不变。

## 顺序切换与诊断表

after_online.py 在 127 校验当前服务、分词结果、客户工具的完整 8 档记录以及 16 份诊断 trace，再通知已有控制器释放自己的服务。两次检查卡空闲后执行独立 DFly 小实验，随后依次运行 P 加宽图与 D 草稿图各一轮，D 保持在线等待后续安排。任一阶段遇到全局 STOP 均中止交接。与前一轮一样，客户端非零退出时检查原始结果与自检项，保留内部测量。

trace_view.py 在汇总表中分别列出单 P 每批的设备跨度和每次通信的跨卡抵达时差。来自诊断采样的时间不用于替代客户工具的吞吐和延迟。

## Flash 离线专家映射的独立校准

使用 make_calibration.sh 从 f23d076、f610f2e2 和 51a1d84 生成独立插件，再用 build_r0_stage.py 生成专用启动器。与 pfix 对照相比只有五个插件文件变化。P 和 D 的 CLI 均已在 127 完成 check-only 验证。检查项包含 Flash W4A8、PCP16 或 DP16、EP16、无副本和专家权重过滤关闭。四种候选均未写入默认服务。注意参数检查不等同于多卡通过。

1. 使用 run_candidate.py precord 256k 或 drecord 256k 做校准。1M 使用 1m。只有在确认资源归属且加 --start 后启动。每轮使用独立服务、计数目录和编译缓存。P 使用客户工具生成的第 3 组后缀，实际性能对照使用前两组。D 使用回放集先填充 80 条，再测算路由。D 采样与正式集有重合，应在报告中注明。
2. 等全部请求结束且队列为空，16 张卡确认快照起点后发起校准样本。收齐计数与补齐信息，核验每层活跃路由总数、16 卡参与以及所有 41 层的 512 个槽位均为一一映射。保留 placement.summary.json 中的原始分布、估算分布和哈希。估算无法替代速度与输出等价验证。
3. pmap 和 dmap 仅接受同角色、同桶且哈希一致的映射。只在已通过权重映射、数值和启动校验后用于独立对照，计分服务不执行路由计数。保留原始对照与新的结果，不将 R0 混称为正式版的 R16。主机上的 check_recording.py 可用合成观察验证阶段转换和错误输入。

## 12 月 17 日午间单 P 预约

10:20 释放时 256K 加宽图刚进入启动阶段，无计分结果。保留该目录。noon_p.py 在本地时钟到 12:00 后才允许接收交接，并且只归档本次上午的空文件标记。新的停止指令生效时，原标记的时间或者身份会变化，计划必须退出。只有 pod2c2 可以执行，计划只使用单 P。由系统计时器触发，启动前两次核对 16 卡的 hy-smi、pod 和进程清单，发现其他任务时继续等待。

对照为 segment_pencode_256k。新目录为 segment_pwideencode_256k_r2，保留在线分词和图内存修复，唯一参数变化是 PIECEWISE 捕获尺寸。计分与诊断采样隔离。check_pause.py 在临时目录核验停止信号、时间边界、中断重试、原始结果保护、实验启动文件和 DFly 独立开关。之后是否继续切换以测量结果和节点安排为准。

### 16 卡 P 算子拆分

在独立采样后运行 `python3 -B p_hotspots.py 采样目录 结果目录`，两个目录与 `prefill_steps.py` 的输入和 steps.csv 所在的目录一致。每个 rank 只取占据时间最长的主流注释序列，逐步核验 41 次 MegaMoE、42 次 MLA 和 16 卡批形状。与区间相交的其他流记录按边界裁切，因而与完整采集的 rank_skew.csv 范围稍有差别。

- p_groups.csv 和 p_symbols.csv 给出每卡每批均值、原始符号以及按总调用数加权的单次耗时。
- p_coverage.csv 给出 16 张卡的批内时间分解，单位为微秒。单个设备事件独占、多个事件重合与无设备事件三项之和应与跨度一致。批间时间单列。只计可追溯到 hipGraphLaunch 的设备事件。
- 设备独占时间可能包含等待。采到的批形状不同，应与 P分批耗时、P跨卡时差联合解读。独立采样不参与客户计分。

`python3 -B check_hotspots.py` 用 500 组整数区间做跨流重叠和边界自检。

### 1M 单 P 的 MQA 实验

使用 `run_candidate.py pcompactencode 1m` 离线核验启动配置。基线为 segment_pencode_1m，保留在线并行分词、40960 的 token 预算、原分段图和 16 卡。使用包含 PCP 存储修复的已校验候选目录，额外候选开关保持关闭。只为 1M 的 P 启用 compact，避免混入 256K 或 D 的测量。使用客户原客户端和两轮测量，不修改请求。

1M 并发 8 的独立 trace 中，rank 0 对同一层执行 5 个 437 行块和末尾 345 行，共 2530 行。日志中的缓存步幅为 2015232 字节。每卡行数可能不同。启动脚本会清除继承的 MQA 选项，所以使用单独的 render_stage 恢复该项。只有原生评分与选择实际返回后才记录 selector=compact。逐卡查验 compact_activation.json 并结合 trace 中的 mask、MQA、TopK、同步和端到端结果解读。未观察到命中时不计算该改动的收益。


## 12 月 17 日单 P 扩展并发

客户工具固定版本的 P 数据覆盖 1 至 8 档，原始计分、逐档判定和 SHA256 原样保留。1M 的在线分词和离线 EPLB 实验、256K 的在线分词和就近绑核实验，在各自完成原工具计分和独立 trace 后，继续用原服务单独测高并发。不与其他服务的计分档混算。用 extend_p.py 调用原始生成器、kit.bench 和统计函数。扩展结果单列，禁止作为客户工具的提交成绩。

- 1M 测 10、12、14、16。256K 测 12、16、18、20、24、32、40。每档两轮，输出 1 个 token，客户端不限速，每轮预热 10 条、正式 10 倍并发。连续两档均值不满足 TTFT 要求则结束该桶。
- 同服务上标准测试、诊断和高并发的输入文件逐条查重。生成器候选列表长度为 5,900，错开后缀起点防止重复。原 vLLM 客户端会对首次探测的同一条请求预热十次，服务端统计含预热，实际命中率随正式请求数变化。
- 单卡指标除以 16。扩展数据使用 P 单测延迟和命中区间检查，并记录逐轮差异和抢占。工作簿显示相对同一实例标准档最优 RPS 的变化。按新服务重跑时保留独立目录，不可直接在相同实例重复整个序列。
- p_tail.py 和 request_breakdown.py 处理服务下的 extra_p 目录，输出 extended_tail.csv 和 extended_latency.csv。对齐时间戳以客户端与服务同机为前提。P 端主线程样本为 16 个 worker 和一个引擎，不能覆盖所有线程。
