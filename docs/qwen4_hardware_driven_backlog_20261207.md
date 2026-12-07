# 2026-12-07 本轮核对结果

本批候选已完成处置核对，当前结论见[qwen4_pending_candidates_results_20261207.md](qwen4_pending_candidates_results_20261207.md)。组合两轮277.55/265.47 decode TPS，未证明稳定提升，恢复默认关闭基线。D仅组件小收益；F生产准入失败；当前PDL软件能力不满足；随机采样候选精度失败。500未达到。

## 以下为本轮测试前的历史候选设计

# 基于硬件证据的瓶颈与优化备选（2026-12-07）

本轮只做已有数据和源码的CPU分析，没有启动GPU任务、服务、编译或新benchmark。目标仍为用户指定的vLLM bench、8192输入/1024输出、BS1、排除prefill的decode性能；500 TPS尚无达成证据。所有后续实现留在插件，不修改vLLM。

## 先解释为什么不能同时跑满带宽和算力

BF16 M3/N2048/K4096有用计算量50,331,648 FLOPs，逻辑读写16,814,080 B，算术强度仅2.99342 FLOPs/B。若仅以本卡独立copy的1694.19 GB/s作理想访存参考，数学有效吞吐约5.07 TFLOPS；这不是284.81TFLOPS大矩阵计算参考所需的工作量/复用率。因此有用算力低不能解释为存在几十倍可兑现加速，copy参考也不等于该GEMM可达到的读带宽。

BF16指令计数268,435,456 OPs为有用计算的16/3倍，符合M3落入16行tile的padding。内核理论occupancy20%，LDS32KiB使每CU理论上仅2个threadgroup，而VGPR上限为6个；不能仅看到256VGPR就宣称主要由寄存器限制。实际achieved occupancy百分比缺失，理论值不能替代。128个工作组和短执行窗口也使启动、铺开/排空成本不能充分摊薄。

MoE样本gate权重负载约40MiB、down约20MiB，有用ops/独立权重字节约2.7，低于高复用矩阵计算情形。当前dot4工具计数不完整，不提供虚假的“总算力峰值占用率”。同地址只读诊断在去掉dot4/scale/输出并同时改变寄存器后，gate27.97→26.46μs、down17.19→15.84μs，说明大部分耗时仍存在于当前访存/寻址/调度形式；这不是dot4单项因果消融。进一步理想unique只读仍约23.18/13.30μs，不能以2GiB流式读速度直接推算20/40MiB算子的可达时间。

## 分族证据与归因边界

|算子族|已观测|更可能的机制|还不能证明|
|---|---|---|---|
|HC combine/norm、finish|12/4个TG；实际waves/CU约0.53/0.15；每步83/82次|单次工作量少，整卡并行度不足；固定调度、归约、依赖占比高|HBM带宽低不能证明访存效率差；不能直接通过加TG解决同一个归约|
|BF16 output|16行tile处理3行；32KiB LDS；理论occupancy20%；SQTT wait明显|tile浪费、资源限制、短窗口访存延迟隐藏不足|不能把全部s_waitcnt精确归到HBM；NN与NT不同内核不能混为实现AB|
|QSA sparse|96TG；16KiB LDS；理论occupancy40%；FP8→FP16转换对应cmp/cndmask；依赖indices→block table→KV|转换指令、gather依赖、较小并行度；低外存吞吐不排除访存延迟瓶颈|不是已经证明L2或FP8转换是唯一主因；需要完整attention链AB|
|MoE gate/down|已有较高读流量；load/wait占跟踪指令时间；同地址只读仍慢|短窗口、间接寻址及请求产生/返回延迟；单纯削减dot4算术空间有限|尚未唯一定位HBM控制器、L2或地址发射中的哪一项；dot4峰值利用率缺项|
|QKV/GDN|QKV访存与等待明显；GDN存在逐token递推及状态读写|访存依赖、递推关键路径、验证位置状态物化|不能以低矩阵利用率评价非矩阵状态核；不能跳过投机接受状态语义|

top10硬件计数主要是独立fixture，与正式服务trace不是同一次在线采集。SQTT来自被跟踪的SE/CU/wave，其opcode时间比例不是整卡墙钟stall百分比。SPM导出zero wave cycles，不能据此声称某一种等待比例已经测准。约2.7%kernel区间空闲、并入拷贝后约0.9%来自带profiler窗口，不能当作干净服务CPU开销或外推TPS。

## 优化候选及验证顺序

### P0-A：QSA FP8转换的指令实现特化（新增机制）

位置：只读源快照readonly-core/vllm/models/qwen4_exp/amd/ops/qsa.py的FP8转换分支，实际代码由插件替换或注册实现，vLLM文件不改。

- 保持QK的BF16输入、PV的FP16输入以及在线softmax顺序，只尝试替换FP8→BF16/FP16转换的指令展开。
- CPU先枚举256种FP8位模式检查转换，包括次正规数、正负零、最大有限值及NaN约定；不允许把e4m3fn与fnuz混同。GPU可用后再验证安装后端的真实cast位模式行为及完整attention精度。
- 先检查当前ISA是否已经使用最短的支持指令；若是则关闭。若存在多条比较/选择展开，再比较精确位操作/打包转换；LUT仅作备选，其查表流量与延迟必须计入。
- 验收：完整sparse+merge+gate变快，同时看动态cmp/cndmask指令、VGPR/LDS与等待变化。静态ISA变短不等于性能已经改善。
- 不重复先前失败的FP16 QK替换、双FP8 QK或late-V-load。

### P0-B：QSA物理KV槽地址在现有索引生产者内提前解析（新增机制）

- 检查当前top-k索引扩展生产者能否在同一次launch中生成物理slot/有效标记，attention直接用slot访问K/V，减少热循环里的indices→page table→KV串行依赖和重复地址计算。
- 不排序、不做跨query union、不改变选中token、重复次数和softmax顺序；不为元数据预处理额外增加launch。
- 必须核对block table发布时间、cache write先后关系、无效页、不同请求/层、draft索引复用与int64地址溢出；若索引生产者时点还没有最终页表，不允许复用旧地址，关闭该准入。
- 验收：整条index扩展+attention+merge链，与原layout/真实选择一致；记录元数据额外字节、地址依赖和实际时延。仅移动指令却未缩短完整链就关闭。

### P1-C：BF16输出GEMM的LDS/等待指令调度定向优化（新证据驱动的研究）

- 从现有正确NT kernel着手核对LDS双缓冲、prefetch与wait位置，尝试减少32KiB LDS占用或不必要的装载/同步，避免普通M/N/K/warp无目标网格扫参。
- 先做ISA/资源经济分析，必须显示明确减少LDS/等待或增加有效独立访存；单纯VGPR下降不构成保留理由。
- 保持BF16权重与原FP32累加/输出舍入契约，无额外量化和权重精度变化；若改变归约顺序需走原有数值门槛。
- 同层不同权重、冷权重轮换和完整输出链计时；不以同一权重连续重放代替服务收益。
- 已有向量BF16、FP16 dot2、输出split-finish→HC融合均失败；该项不重跑这些实现。需要新ISA调度才能重新打开，属于风险较高研究项。

### P1-D：MoE路由地址准备移到现有router finish生产者（新增、小收益候选）

- 检查是否能在原有finish_router中一次生成gate/down共享的expert基址偏移、token行号和有效标记，避免每个projection CTA从expert ID重新走相同地址准备依赖。
- 不改专家顺序、概率、量化、dot4归约或权重格式，不增加准备launch；INT64指针/步长和不同层权重生命周期必须显式传入。
- 这只能针对元数据关键路径，不能消除40/20MiB权重负载，不预估巨大收益。与先前expert排序/地址pitch/cache policy不同。
- 验收：完整router+gate+quant+down链，实际路由及边界逐位检查；准备成本或额外metadata load抵消收益即关闭。

### P1-E：组合已通过的两个元数据融合（现有候选，非新成果）

- input-prep的3→1 kernel已测完整链6.9925→3.5404μs，greedy/计数的4→2 kernel约省2.85μs/步；尚未接服务。
- owner必须通过显式输入输出和原生fallback接入，不缓存激活/指针，不增加CPU同步；检查真实trace调用数量。
- 两项约6.3μs/步只是合成组件窗口节省，不能拿来宣称可达到500TPS；适合与更大的核心改动组合测。

### P2-F：GDN选择性状态物化（已有研究，低优先级）

- 原先保存最终状态+重放因子的实现仅部分配置严格通过；合成接受分布加权约39μs/30层，未包含owner、请求槽复用、prefill与fallback成本。
- 可继续保留为组合研究，需先完成请求代际和状态发布生命周期设计。避免为了低于百分之一级的未证实收益进行复杂状态缓存重写。
- 不重复失败的QK归一化迁移、paired-head和三角rank expansion。

## 当前不优先重开

共享专家多stream、输出权重侧流预取、普通MMAC/dot4替换、专家排序/复用/cache/地址pitch、QSA split32与union、整段cooperative HC、完整MoE单CTA融合、输出finish→HC融合均已有失败或服务收益未确认的记录。不能因为“带宽没满”就重新无目标扫参数，也不能把NVIDIA PDL直接等同HIP cooperative grid sync。

优先开展A/B两项CPU源码与转换语义准备；GPU可用后先做有明确关停条件的完整链对照，随后C/D；E作为组合项，F低优先级。没有新增TPS承诺。达到500需要清洁端到端decode时间和真实MTP接受率同时改善，硬件利用率提高本身不是验收目标。

## 证据路径

- D:/archive/qwen4/w8a8/nmz30_top10_xprof_hcuopsim_20261207/完整报告.md及top10-resources.csv、top10-sqtt.csv、top10-shapes.json。
- D:/archive/qwen4/w8a8/nmz30_bf16_gemm_calibration_20261207/report/BF16对齐报告.md及replay-metrics.json。
- 本地full-backlog-current.txt的2026-12-07 04:58、05:10、05:18诊断及最新实验关闭记录。
- 本地HANDOFF_launch_reduction_20261207_zh.md及CURRENT_STATUS_zh.md，正式成绩与新GPU测试状态分别核对，不借用旧准确率成绩。
