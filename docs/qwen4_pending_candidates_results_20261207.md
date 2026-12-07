> Follow-up 2026-12-08: this report is historical. See [the current closeout](qwen4_bs1_closeout_20261208.md) for the QSA cache improvement, independent third repetition,155/164 accuracy and currentGPU2 counters.

# 待验证优化项：本轮结果（2026-12-07）

本批候选已有处置结论；**500 decode TPS未达到**。主验收始终为原生vLLM bench serve：random、8192输入、1024输出、40请求、BS1、range0、temperature0、ignore-eos、seed42、2次warmup。物理GPU2、容器原版0.33、W8A8、原生learned MTP2、完整248320草稿词表、FULL decode图，HIP_GRAPH_ACCUMULATE_DISPATCH=0。只修改插件。所有GPU实验串行，正式bench没有profiler。

## 正式服务对照

| 配置 | decode TPS | mean TPOT ms | MTP平均接受长度 | 成功 |
|---|---:|---:|---:|---:|
| candidate-1 | 277.549548 | 3.602960 | 2.695229 | 40/40 |
| candidate-2 | 265.473586 | 3.766853 | 2.587392 | 40/40 |
| restored-baseline | 276.415076 | 3.617748 | 2.683724 | 40/40 |

组合两轮合并为271.377292 TPS，按80个请求的合并mean TPOT取倒数。历史完整词表三轮为280.14435、269.45619、267.09244 TPS，合并272.11406 TPS。各轮输出及接受长度也变化，不能把这些差值全部归因于kernel速度。当前组合未证明稳定提升，保留恢复后的基线；E默认关闭，G本轮新增的生产hook撤回，复现实验源码保存在仓库外。组合与恢复基线均通过10/10 smoke，本轮没有重复运行完整164题。

decode TPS = 1000 / 官方mean TPOT；每请求TPOT = (latency-TTFT)/(output_len-1)。完整核验40/40成功、每条8192/1024、errors为空，不剔除慢请求。官方output_throughput包含prefill时长，不作为这里的decode TPS。

## 各候选的结论

| 项目 | 验证和测量 | 处置 |
|---|---|---|
| A：QSA FP8精确位转换 | 对齐安装后端全部256种位模式，包括其两个特殊BF16结果；4组fixture、改变输入的图重放逐位一致。M1完整链26.94078→37.33117 μs，M3 53.73863→65.77916 μs，其他两组也退步 | 关闭当前实现；移位展开增加，没有减少目标比较/选择指令 |
| B：索引生产者预解析物理KV偏移 | 20组完整链逐位检查通过，包含大于int32的物理stride与无效页。M1 31.97651→42.24743 μs，M3 59.12101→92.24206 μs | 关闭；额外metadata读写计入，没有新增launch，整链仍明显变慢 |
| C：BF16输出LDS/wait调度 | 原Triton控制16.25804→19.98828 μs；async buffer-to-LDS报cannot prove ring。关闭async后的pingpong、local-prefetch、max-ILP三种可编译方案均通过数值门槛，仍约16.26→19.95–20.04 μs，全部0/12胜 | 保留native GEMM。不是宣称gfx938不支持所有LDS优化；关闭这些具体实现 |
| D：router预解析专家地址 | 64/32位初版均180组、16阶段逐位一致，但约63→248–250 μs。ISA证实向量load退化成标量。恢复静态已证明的对齐后，180组再通过，完整链61.72794→61.22961 μs，12/12胜，下降0.807% | 仅小幅组件正收益；没有服务TPS证据，不接默认运行路径。不能把约0.50 μs/MoE链的组件收益当线上收益 |
| E：input-prep与拒绝采样元数据组合 | 49组完整native owner检查、13类守卫/回退通过。0.33没有新版本drafted/verified链，保持sample_tokens原方法，仅融合其实际存在的sampled/rejected计数，不生成无用指标。实际服务selected超过3万次 | 修正0.33兼容性，保留原有默认关闭开关；服务组合结果见上表 |
| G：BS1 target logits恒等gather消除 | CPU元数据与精确源码契约守卫；图重放改变输入及padding/stride逐位通过，组件13.83039→11.95786 μs。真实服务selected超过3万次，原certified head仍选中且32次校验无失败 | 组合没有稳定TPS增益；撤回本轮生产hook，保留外部实验源码/证据。不能据组合成绩判定其单项一定负收益 |
| F：GDN选择性状态物化 | 本轮真实native/candidate kernel、合成同shape状态：同请求全接受一致；新请求复用slot而不重置私有cache时不一致；正确重置后恢复一致 | 当前实现不准入生产。请求代际失效、部分接受状态发布、prefill/fallback owner尚未实现；这不是证明该方向永远无收益 |
| H：CPU空泡与graph外launch | 真实trace逐项确认launch减少；另按请求decode窗口采/proc线程schedstat，并按correlation匹配下一kernel的HIP API。见下一节 | 未找到由CPU抢不到核或提交过晚造成的大空泡；不能从低有用算力直接推导CPU瓶颈 |
| 独立temperature1：分块精确top-k20/top-p.95 | 保留边界相同logits给native处理ties/RNG，尝试并行预筛选后调用原native掩码。M1 324.86968→1170.22890 μs，0/12胜；M3 BF16舍入输入出现2个mask差异，精度门槛失败 | 关闭具体实现；不降低精度门槛，不混入temperature0主验收 |
| HCU等价PDL能力 | 普通hipLaunchKernelExC成功并写12345；programmatic serialization属性返回错误1；设备侧signal/wait接口编译失败，当前安装头/运行时不提供所需可用契约 | 当前软件栈下关闭这条移植路径。不把cooperative或自旋同步冒充PDL，也不推断所有未来HCU软件都不支持 |

除D外的组件计时均不是当前线上TPS。D也是组件证据，未做生产接入，不列为已获得的端到端优化。没有将周期投机、强制接受或裁剪词表作为本轮方案。

## Launch与CPU/GPU间隙统计

新、旧窗口各72次hipGraphLaunch，候选22656个kernel，恢复基线22752个kernel，净减少96次。input_prep新增24次，替代3×24次准备kernel；greedy_reject_metadata_finish新增24次，替代2×24次拒绝/计数kernel；恒等gather减少24次。两个trace都没有ProfilerStep标记，不凭72次graph launch假定准确step数。时间线受profiler扰动，不用它计算验收TPS或带宽/算力利用率。

候选kernel区间的并集间隙为6942.989 μs，其中4718.961 μs与GPU memcpy/memset活动重叠，扣除后2224.028 μs，约占250245.813 μs窗口的0.889%。18576/18576个间隙均能匹配下一kernel的HIP调用，所有对应API已在间隙开始前返回；没有观察到CPU尚未进入下一启动API造成的间隙。恢复基线对应数据单独保存在gap-correlation-summary.json。该方法不能从API提前返回进一步唯一定位GPU等待原因，也不代表硬件利用率。

无profiler的CPU采样每100 ms读取API/子进程各线程schedstat，以原生bench的[start+TTFT,start+latency]裁剪计数差，边界区间按重叠比例分摊。第一轮组合decode墙钟147.433 s，engine主线程runtime 113.300 s、运行队列等待2.365 ms；后者不支持CPU争核假设。runtime可包含驱动工作，不能当纯Python开销；睡眠时间不是运行队列等待，多个线程runtime也可互相重叠。

## 原始证据

日志根：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112`。

- A：`pending-fp8-native-exact-203412/fp8-complete-chain/result.json`；特殊位模式见`pending-qsa-diagnostics-203023/fp8-patterns`。
- B：`pending-qsa-diagnostics-203023/physical-slots`。
- C：`pending-bf16-lds-204901`及`pending-bf16-lds-v2-210012`，含编译错误、数值检查、轮换权重计时及ISA。
- D：`pending-router-offsets-203922`、`pending-owner-checks-205229/router-offsets32`、`pending-final-checks-211611/router-offsets-aligned`。
- E owner：`pending-metadata033-v2-210333/owners`，保留前一版契约失败记录。
- E/G服务：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/pending-metadata-serving-210707`，含两个bench原始详细JSON、完整输出、metrics、命令、smoke、服务配置及真实路径审计。
- 其余与恢复基线：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/pending-final-checks-211611`；`independent-verification.json`、`trace-comparison.json`、各trace的gap-correlation-raw/summary、每轮cpu-schedstat.jsonl及cpu-decode-analysis.json。
- G本轮生产实验源码：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/pending-final-checks-211611/candidate-runtime-sources`，含源码SHA；工具和实验文件不提交插件仓库。

当前服务配置：`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/pending-final-checks-211611/baseline-recovery/service/service.json`。本报告记录被测实现的有限结论，没有宣称所有未来实现已穷尽；500需要新的可验证机制，不能叠加已关闭方案或重复将组件收益当服务收益。
