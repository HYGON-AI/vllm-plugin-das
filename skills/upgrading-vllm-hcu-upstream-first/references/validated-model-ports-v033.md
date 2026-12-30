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
   不能固定 NVIDIA 类或绕过 ROCm forward 分派。
2. 分开核对权重、scale、分片、packing 与 native 执行 ABI。
   packing 元数据/形状测试不能替代 GPU 数值和变输入 Graph。
3. reload 按新的 checkpoint 原始 tensor 重新打包，将新值复制进 Core 保留的
   参数/Graph 存储，并将量化与 kernel 状态绑定最终存储。不能以 prepared 标志、
   相同对象或旧指针认定权重未变。用两代 checkpoint、稳定地址及更新数值的回归验证。
4. 新 extension entry point 同步严格 source/wheel metadata 白名单与真实安装态检查。
   生产包是 adapter_extension，不能只更新 legacy vllm_hcu 树。
5. DSA 消费者由配套 Adapter 接线；不加全局 DeepGEMM alias 替换。
   部署记录应分开 Attention backend、MoE backend 和 indexer provider，三者不是同一个开关。

## 迁移与提交

逐项写明“官方复用 / Adapter 差量 / Plugin 差量 / 待验证”，先检查目标实际实现，
不要整文件覆盖或复制旧模型主体。合入相关 PR 后重新比较目标树，退休已覆盖补丁。
Plugin PR 以 v0.33.0 为 base，避免误选 028 引入跨版本提交；Adapter 使用所选目标 main。
模型依赖跨仓时关联配套 PR，并区分历史运行、当前源码检查和最终安装验收。
本参考整理使用 AI 辅助，未新增运行时实现或重跑模型。

原始启动/评测命令与证据边界：
[MiniMax-M3](../../../docs/validation/minimax-m3-v033/README.md)、
[MiniMax-M2.5 INT8](../../../docs/validation/vllm033-minimax-m25-int8-tp8.md)、
[GLM-5.3 FP8](../../../docs/validation/glm53-channel-fp8-service.md)。
这些记录保留历史来源；后续 review 修复不能继承旧模型分数作为新 head 验收。
