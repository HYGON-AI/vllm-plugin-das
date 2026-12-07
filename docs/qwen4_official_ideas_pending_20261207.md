# 2026-12-07 本轮核对结果

本批候选已完成处置核对，当前结论见[qwen4_pending_candidates_results_20261207.md](qwen4_pending_candidates_results_20261207.md)。组合两轮277.55/265.47 decode TPS，未证明稳定提升，恢复默认关闭基线。D仅组件小收益；F生产准入失败；当前PDL软件能力不满足；随机采样候选精度失败。500未达到。

## 以下为本轮测试前的历史候选设计

# 官方思路核对与待优化项（2026-12-07）

## 验收和当前成绩

继续使用用户指定的官方 vLLM bench：random、8192 输入、1024 输出、BS1、40 请求、temperature=0、ignore-eos、seed=42。最近已核验成绩为 256.349404024 decode token/s、meanTPOT 3.900925784 ms；decode TPS 定义为 1000/官方 meanTPOT。整场 output throughput 189.412027103 token/s 包含 prefill 时长，不替代此指标。500 尚未达到，本次文档更新没有产生新的性能成绩。

用户已重新授权使用 GPU。只读查询显示物理 GPU0 空闲、当前容器没有本任务的服务/控制进程。后续仍仅修改插件，HIP_GRAPH_ACCUMULATE_DISPATCH=0，禁止周期/合成投机；正式 bench 与组件测试/硬件计数分开进行。

## 用户提供的官方五类思路是否试过

| 思路 | 已完成证据 | 还值得做的部分 | 当前判断 |
|---|---|---|---|
| 同图 MTP、GPU 原地更新元数据 | 只读核心源码已有 `_run_fused_multi_step_decode` / `_fused_multi_step_decode`、元数据原地更新；历史 runtime 支持标志为真。MTP2/MTP3 的独立 trace 都为 3 次 graph launch/step。MTP3+prefix+QSA 组合 256.914672→239.913649 TPS，已回退 | 对实际 graph 内容和剩余 graph 外元数据逐项确认，避免重复已有实现。MTP2 只有一个额外 draft decode 步，不能直接照搬“合并第2、3步”的收益。没有新机制不重测 MTP3 | 有原生实现和相关实验；不能称该思路尚未采用，也不能仅凭 graph 次数证明所有内容已融合 |
| 并行 top-k20/top-p0.95 采样掩码 | 做过 temperature1/top-p0.95/top-k20 的 SPEED-Bench 可访问子集，176.222665 decode TPS；输入自然长度32–2450，非8K。当前已保留的是 greedy rejection/counts 快捷链 | 随机采样的分块词表精确掩码还没有专项优化/AB。必须保存精确 top-k/top-p、ties、随机数与拒绝采样语义 | 独立场景候选，不提升当前 temperature0 主验收的采样掩码路径 |
| PDL 依赖启动 | 做过 HIP cooperative 全局/局部同步、shared-expert 多stream、输出预取等实验；cooperative MoE约81.51→115.01us、局部团队约65→106us，均退步 | 先查本机 HCU runtime/编译器是否有真正的依赖启动机制；需要确认 readiness、内存可见性和进度保障 | 这些实验不等同 CUDA PDL；没有证明本机支持等价实现，不能承诺直接移植 |
| HC 门控残差链重叠/融合 | 多种 norm/down/up、partial、operand reversal、cooperative 与 MoE→HC 融合已测。norm reload 完整链20.027→32.238us；有序统计融合78.777→88.527us；operand reversal全部0/12胜 | 新证据指出 BF16 的32KiB LDS/20%理论occupancy，可以研究具体 LDS/wait 调度。需减少实际资源和等待，不能只少一次 launch | 已广泛试过，但官方 PDL 式三核重叠未被等价验证；仅保留新机制 |
| GDN 投影→卷积→递推→输出 | QKV+conv 已融合；早期单项服务约+0.55%，作为组合项保留。prepared-gates 组件42.437→41.658us；后续BA调度41.677→41.601us，后者未接服务。norm/output等融合已退步或精度未过 | 选择性状态物化尚未完成生产生命周期；prefetch提前必须先证明真正独立且不会阻塞生产者、破坏状态发布 | 部分已做，仍有研究点，但当前证据不支持大幅收益 |

上表的历史数字来自不同阶段，不能相加，不能用不同 workload/MTP 深度的差值宣称单项加速。源码支持标志、组件通过、服务路径确认和正式吞吐通过是四种不同证据。

## 待优化队列

| 顺序 | 项目 | 状态 | 核心验证门槛 |
|---|---|---|---|
| P0-A | QSA 精确 FP8 转换指令特化 | 新假设，尚无新GPU实验 | 256位模式/格式一致，QK仍BF16、PV仍FP16，完整attention链收益 |
| P0-B | 现有索引生产者提前解析物理KV槽 | 新假设，尚无实现/新GPU实验 | 无额外launch，最终页表可用，无旧地址/发布/越界问题，索引+attention总链收益 |
| P1-C | BF16 output 的 LDS/wait 定向调度 | 新机制研究，待ISA审查 | 相同权重和精度契约，具体减少LDS或等待，轮换权重/完整链收益 |
| P1-D | router finish 共享专家地址准备 | 新假设，小收益 | 保留路由/量化/累加，不增加launch，router+gate+quant+down总收益 |
| P1-E | input-prep3→1与greedy/计数4→2组合接入 | 两组件已通过，生产owner未接 | 显式输入输出、原生fallback、无激活/指针缓存，实际trace路径成立 |
| P1-G | BS1 target logits 恒等gather消除 | 仅源码想法，未实现/未验证 | CPU元数据证明identity、审查alias及后继写入，非适用路径原生fallback |
| P1-H | 剩余graph外launch与CPU间隙归因 | 历史trace已有预算，完整内容审查待继续 | 952 kernel/step、46个graph外kernel来自历史构造文本trace，不假称当前random在线计数；无profiler条件下确认CPU/提交间隙，不把2.7%profile gap当CPU占比 |
| P2-F | GDN 选择性状态物化 | 部分配置组件通过，未接 | 请求代际/slot复用/prefill/fallback/状态发布契约先成立，再评估总成本 |
| 独立场景 | 随机采样精确分块top-k/top-p | 尚未专项优化 | 独立temperature1场景，不与主验收混算 |
| 条件研究 | HCU等价依赖启动/跨kernel准备重叠 | 能力未确认，未实现等价PDL | 先找到可用runtime/compiler机制，禁止把全局自旋或cooperative同步冒充等价 |

六项硬件驱动候选的详细准入、关停条件和原始证据见 `qwen4_hardware_driven_backlog_20261207.md`。没有明确新机制，不重开 tile/warp/cache、全MoE融合、旧QSA数值替换或失败的HC/GDN融合。

## 证据

- 插件 `docs/qwen4_decode_optimization_backlog.md` 最近日期章节。
- 插件 `docs/qwen4_mtp3_prefix_combination_result_20261207.md`。
- 插件 `docs/qwen4_native_mtp_index_refresh_plan_20261207.md` 以及 canonical backlog 后续结果；计划文件本身不是成功结果。
- 插件 `docs/qwen4_speed_bench_qualitative_20261207.md`。
- 本地 `CURRENT_STATUS_zh.md`、`HANDOFF_launch_reduction_20261207_zh.md` 与已归档GPU恢复报告。
- 核心只读源码 `vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py` 中两个 fused multi-step 函数。
