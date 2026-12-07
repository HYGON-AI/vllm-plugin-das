# vLLM 0.33 模型迁移案例：先复用，再补最小差量

这些案例用于决定迁移位置和验证方法，不是当前任意安装组合的验收凭据。
先固定旧分支、目标 Core、Adapter、Plugin、DTK/native build 和 checkpoint 的实际身份，
再按子功能核对官方实现；模型类、接口名或后端参数相同不表示语义、布局和执行内核相同。
历史运行使用 HCU Core 6d95a597，而非原始官方 4ba787ec；不得把两者混称官方已覆盖。

## 案例与证据边界

| 模型 | 可复用的决策 | 历史观察及限制 |
| --- | --- | --- |
| MiniMax-M3 | Core 模型/Attention 数学/缓存管理；Adapter 接口与启动参数桥；Plugin 分页 FlashAttention 兼容 | Triton MoE 路径服务通过，HumanEval 163/164；不证明 AITER MoE、性能、多模态或 MTP |
| MiniMax-M2.5 Channel INT8 | 目标 HCU Core 的公开 INT8 接口与已有 HcuAiterInt8Experts | 服务通过，HumanEval 156/164；PR583 无新增生产实现，身份未完整绑定，不是可复现验收 |
| GLM-5.3 Channel FP8 | Core 模型、CT 加载、TP、top-k/metadata；目标及 MTP 的局部 HCU provider | 服务/Graph 及 HumanEval 155/164 属于历史组合；后续分派/reload 修复未重新完成整模型验收 |
| Qwen4-35B-A3B，BF16 权重 / FP8 KV | Core 模型及 MoE；Plugin 仅选择共享专家的既有 HIP SiLU | 内层真实张量重放已定位独立编译的激活差异；局部对齐不证明全部 logits、HumanEval 或端到端性能对齐 |

上述分数不证明 028 等价、性能收益、长上下文、工具调用正确性或正常退出。
M2.5/GLM 历史日志仍有 worker grace timeout/SIGTERM 与 nanobind 诊断。
后补的清单不能倒推绑定历史运行；重新验证须保留新的来源、权重/native 身份、
完整启动命令、原始日志与逐题评分，分别记录起服务、数值、变输入 Graph、HumanEval 和生命周期。

## Plugin：局部 provider 与布局兼容

### MiniMax-M3：BF16 128-token KV 页

来源：[Plugin PR591](https://github.com/HYGON-AI/vllm-plugin-das/pull/591)；
配套 [Adapter PR289](https://github.com/HYGON-AI/adapter-das/pull/289)。

先核对混合 dense/sparse Attention 的实际页大小与 vendor wrapper 路由。
本案例在 M3 BF16 128-token 页使用有界 active-KV gather 后交给已有连续 varlen 接口，
复用 Core gather 与厂商计算，不替换缓存分配/归属。decode 同样可能走 gather，
因此不能由“能启动”推导性能改善。

128 页准入仅限目标模型配置（minimax_m3_vl /
MiniMaxM3SparseForConditionalGeneration）及 BF16；普通 BF16、无配置上下文、
非目标模型继续原有页支持。不能为一个模型全局扩展页大小列表。
测试须包含非目标配置拒绝/原路保留，及不同有效长度的 prefill/decode。
已验收启动使用 --moe-backend triton；后续 AITER MoE 候选需要独立验证。

### MiniMax-M2.5 Channel INT8：复用现有能力

来源：[Plugin PR583](https://github.com/HYGON-AI/vllm-plugin-das/pull/583)。

先确认目标 Core 公开 INT8 backend registry 接口，再让已有 HcuAiterInt8Experts 接入。
原始官方 4ba787ec 与历史 HCU Core 6d95a597 的接口不同，不能仅看版本号判断支持。
本案例没有新增生产代码；required-capability 配置只是缺失时提前失败，不会创造接口。
显式 --moe-backend aiter 只代表后端选择；配置缺失时存在整调用 Triton fallback。
保留实际路由证据，不能将全部形状写成 AITER ASM 或宣称性能提升。

### GLM-5.3 Channel FP8：目标与 MTP 的局部实现

来源：[Plugin PR581](https://github.com/HYGON-AI/vllm-plugin-das/pull/581)；
配套 [Adapter PR275](https://github.com/HYGON-AI/adapter-das/pull/275)。

1. 复用 Core 模型/CT 加载/TP，仅对已准入 Channel-FP8 目标及其 MTP 配置选择 HCU MoE。
   非目标 BF16、未量化 GLM、DeepSeek MTP 必须委托原 Core 平台 factory，
   不能固定 NVIDIA 类或绕过 AMD forward 分派。
2. 分开核对权重、scale、分片、packing 与 native 执行 ABI。
   packing 元数据/形状测试不能替代 GPU 数值和变输入 Graph。
3. reload 按新的 checkpoint 原始 tensor 重新打包，将新值复制进 Core 保留的
   参数/Graph 存储，并将量化与 kernel 状态绑定最终存储。不能以 prepared 标志、
   相同对象或旧指针认定权重未变。用两代 checkpoint、稳定地址及更新数值的回归验证。
4. 新 extension entry point 同步严格 source/wheel metadata 白名单与真实安装态检查。
   生产包是 adapter_extension，不能只更新 legacy vllm_hcu 树。
5. DSA 消费者由配套 Adapter 接线；不加全局 DeepGEMM alias 替换。
   部署记录应分开 Attention backend、MoE backend 和 indexer provider，三者不是同一个开关。

### Qwen4：opaque MoE 内仍可能有单独编译的激活

先区分权重精度与 KV 精度。这里的 Qwen4-35B-A3B 是未量化 BF16 权重；
gfx938 的 E4M3、gfx936 的 E5M2 指主 KV cache，不代表 W4A8 MoE。
基线 QSA 优化见 [Plugin PR604](https://github.com/HYGON-AI/vllm-plugin-das/pull/604)。

Graph/eager 在 shared 分支不同、外层 `emulate_precision_casts=True` 无效时，
不要仅因 `MoERunner._forward_entry` 是 opaque `moe_forward_shared` 就排除编译差异。
沿真实对象继续检查：

1. `Qwen2MoeMLP.act_fn` 是否为 `SiluAndMul`，实际分派是 HIP 还是
   `forward_native`；并记录 replicated/fused shared、量化方法和 TP/EP。
2. `vllm.model_executor.custom_op.CustomOp.dispatch_forward()` 和
   `maybe_compile()`：未启用的 `SiluAndMul` 可以在 opaque 调用内部单独
   `torch.compile(forward_native)`。这次编译不显式合并外层模型的
   `inductor_compile_config`，所以外层开关的阴性结果不能单独排除内层编译。
3. 对拍 shared 输入、gate/up 投影、SiLU 输出、down 投影、输出 gate、
   routed/shared 汇合；不要把 SwiGLU 的 SiLU×up 混成末尾的
   `sigmoid(shared_expert_gate)×down`。同一冻结输入和真实 TP 权重的局部重放
   应能解释实际差异，不能仅靠类似表达式的合成探针归因。

Plugin 的局部策略在
`adapter_extension/src/hcu_vllm_das/moe/qwen4_shared_activation.py`，
由已有 Qwen4 HCU activation 安装。它只针对未量化 BF16 的 Qwen4 shared expert，
使用 `SiluAndMul.enabled()` 子类分派复用 Core HIP 算子，不修改 Core 源码、
路由/权重/归约，也不改所有模型的全局 Inductor 默认。
目标和 MTP 复用同一 Core Qwen4 block，均须验证。
已有 `all` / `+silu_and_mul` owner 保留；显式 `-silu_and_mul`、
其他 dtype、量化配置、缺失或融合 shared、其他 activation owner 保留原路径。

正常启动无需额外环境变量或 SiLU 参数，保留 `FULL_AND_PIECEWISE`。
仅在主动数值排查、希望保留原分派时，可通过 Core 配置显式禁用：

```bash
--compilation-config '{"custom_ops":["none","-silu_and_mul"]}'
```

验收应包含 CPU 准入/原 owner/显式禁用/幂等，及原生 BF16 数值、
`torch.compile(fullgraph=True)`、两组新输入的 CUDA Graph replay。
设备测试须同时被 gfx936/gfx938 车道收集；一种卡的数值通过不能替代另一种。
整模型使用正常安装 wheel，分别记录预热后的 EvalScope HumanEval 全量164题/C64、
重复逐题变化、长提示变体、API错误/截断、MTP接受率和同口径 TTFT/TPOT。
诊断副本、旧 head 成绩和单层对齐均不能代替最终包验收。

诊断 hook 要检查实际计数：磁盘 AOT 可跳过后装的外层 hook。
缺失字段不是相等；需要完整逐层证据时使用独立缓存重新编译。
性能/评分服务移除诊断扩展。Windows `git archive` 也可能套用 CRLF 转换：
显式关闭 `core.autocrlf`，并以 Git 原始 blob 核对包内源码；
只与可能已转换的导出目录比较不够。若发现纯行尾差，保留 SHA/AST 等价记录，
重建规范包并按最终身份验证，不把归一化相同写成原始字节相同。

### Qwen4 性能候选：先证明路径和形状

PR604 已优化 target 长 prefill/混合后缀，不表示 MTP first pass 同样走快 reader。
先由 trace correlation 区分 target、MTP 首段和后续 decode，再核对 draft 自己的
KV owner、索引、phase、capture 状态；不能简单对所有 draft 放开 target 的分段路径。

[Plugin PR618](https://github.com/HYGON-AI/vllm-plugin-das/pull/618) 在上述 SiLU 修复上
继续验证 MTP 首段：`attention/qwen4_mtp_prefill.py` 只包装实际 AMD Qwen4 MTP
的 `MTPSpeculator._prefill`，用 ContextVar 标识调用窗口并在 finally 恢复，
包括异常、嵌套未准入调用和 `skip_sample`。后续 `_multi_step_decode` 不包装。
仅 V2、FP8 KV、FULL_AND_PIECEWISE/FULL_DECODE_ONLY 配置、非 FULL runtime、
非 adaptive、PCP/DCP1 准入；显式 eager 配置保持原路径。
reader 仍要求本层真实 draft marker、相同 token count、CPU phase 验证的连续长后缀，
以及原有 shape/context/stream-capture 约束；使用 draft 自己的 KV、页表、indices
和 descales，不改 target/draft 的写入或采样所有权。无需新增参数或环境变量。

gfx938 两 rank 的真实8180行快照中，phase 后缀从20开始，Core长度分类边界却为4；
G8+G8 与真实输出逐位相同，G12 后缀对 FP64 的误差与 G8 接近。
这只是局部资格；完整包另外跑154项CPU、7项gfx938 HCU，及 HumanEval164/C64。
该次候选标准三轮157/154/157，原eager157/156/157；长变体152对153。
新候选长变体132题达到2048输出上限，55题标准三轮通过但长变体失败。
按约定3pp范围解释，不称所有提示或逐题无损；详细身份和后续复测以PR证据为准。
gfx936 软件准入/CI收集不等同于本轮gfx936整模型硬件验收。

HC 的 `8192→272`、`256→8192` BF16 投影应按真实 M、stride、架构和库构建筛选。
2026-12-08 的 gfx938/DTK2610 组合中，12组形状的 LightOp 公共 `gemm`
均慢于原 Torch；请求 BLASLt 优先只对部分形状有利，其他形状反而变慢。
这是单算子筛选，不是模型收益，也不是对未来库版本的永久结论。
不要因接口名含 BLASLt 就替换所有 Linear，或把隔离进程中的全局库偏好开关
当成可并发使用的逐层 provider。先测变输入 Graph/舍入，再验收整模型。

## 迁移与提交

逐项写明“官方复用 / Adapter 差量 / Plugin 差量 / 待验证”，先检查目标实际实现，
不要整文件覆盖或复制旧模型主体。合入相关 PR 后重新比较目标树，退休已覆盖补丁。
Plugin PR 以 v0.33.0 为 base，避免误选 028 引入跨版本提交；Adapter 使用所选目标 main。
模型依赖跨仓时关联配套 PR，并区分历史运行、当前源码检查和最终安装验收。
各案例按各自证据范围解释；本参考的更新不能替代关联实现的运行验收。

原始启动/评测命令与证据边界：
[MiniMax-M3](../../../docs/validation/minimax-m3-v033/README.md)、
[MiniMax-M2.5 INT8](../../../docs/validation/vllm033-minimax-m25-int8-tp8.md)、
[GLM-5.3 FP8](../../../docs/validation/glm53-channel-fp8-service.md)。
这些记录保留历史来源；后续 review 修复不能继承旧模型分数作为新 head 验收。
