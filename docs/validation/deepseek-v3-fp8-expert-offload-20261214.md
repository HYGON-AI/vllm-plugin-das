# DeepSeek V3 Channel-FP8：专家权重驻留约束

Prepared AITER 权重绑定到加载后存储，尚不支持专家 prefetch 的临时设备存储。
本次沿用 Qwen4 已有的精确参数段匹配 guard，在目标量化方法选择、方法构造及
权重准备前明确拒绝会选中专家权重/scale 的 CPU offload 配置。

- 覆盖 auto 选择、prefetch 与 UVA，包括空 selector、专家整体、单权重、scale
  及混合 selector。混合 selector 采取保守拒绝，不猜测非专家何时耗尽 offload 预算。
- 保留关闭 offload、默认驻留、只选 gate/up/down projection 等非专家参数的配置。
- 非目标模型不进入该 guard。仍执行全部 expert scheme 检查和既有 prepared
  binding 校验，未通过取消存储校验掩盖问题。

使用真实 Core OffloadConfig 的 CPU 准入与 checkpoint retained-storage 重载合同：
56 passed、零跳过。覆盖方法选择及构造在准备权重前失败、正常驻留选路和重复重载。
设备用例仍位于 gfx938 lane；本次未跑设备 Graph、专家 offload 推理或完整精度。

最初测试构造了 Core 不允许的 disabled-prefetch/count 配置，已改为通过 Core
校验的有效配置矩阵后重跑；未放宽生产准入逻辑。
