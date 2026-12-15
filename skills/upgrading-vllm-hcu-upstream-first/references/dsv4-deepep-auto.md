# DeepSeek-V4 Channel-FP8：DeepEP auto 与默认 Graph

28 来源：`1228d9e6c37ab883d8c2e30f072c9bc9cdcabe0e`（auto）、
`2434b9b64c6dddeb654122e3c0882a5a0147922f`（DeepGEMM）、
`2f876dd5d5961cd240b4f4f8d6f0eb045967429b`（#405，真实 top-k cleanup）。

Plugin 使用 Adapter all-to-all 注册桥及官方 communicator/runner 扩展接口。
在经核对的 v0.33 Pydantic schema 中加入 `deepep_auto`，保留官方选项，拒绝
未知或已由官方接管的同名 schema；不写回 Core、不篡改用户选择的 backend。

- 限定真实 gfx938 的 V4 Channel-FP8、TP1/DP8/EP8、PP1/PCP1/DCP1。
  不支持的 DBO/EPLB/LoRA/bias、expert reload/offload 显式拒绝。
- eager/piecewise prefill 走 HT；经官方 V2 解析的 decode-only FULL 走 LL。
  不根据小 batch 猜 decode，也不把 capture 内部 runtime NONE 误当 prefill。
- runner/manager 子类使用私有 factory 与 ContextVar 传递真实 capture descriptor，
  warmup/capture 两阶段都一致；保留 Core ForwardContext、类及跨 rank 同步。
- 逐容量核对 RDMA hint 的正值、单调性与 native ABI，不能只看最终正值。
- HT/LL 共用 native buffer，不共用两套 packed expert 权重；拒绝 live 尺寸漂移。
  每 forward 每 buffer 的首个 LL dispatch 以实际 top-k6 清理，操作必须进入 Graph，
  不能仅在 Python 跟踪上一模式或沿用 native 默认 top-k8。
- 两套独立量化配置均使用非 swizzle token scales，保留 scale 存储身份和 clamp10。

`test_deepep_auto.py` 覆盖容量、schema、真实 Core V2 factory、布局及 cleanup 契约。
最终组合已于2026-12-12在nmz10完成原参数 DP8/EP 默认 Graph 服务、功能探针及完整
HumanEval：28 156/164，33 158/164。CPU替身测试本身不是 GPU 传输或精度证明。
依赖模型/DSpark 激活的后续特性；不为任意模型开启此传输，也不承诺调优后吞吐。

## In-place packer ownership

Native Marlin FP8 masked/contiguous packers may mutate their inputs and return
views. DeepEP auto must clone LL's pristine weights and channel scales before
either packer runs, then pack HT from the original tensors. Never feed one
layout's permuted storage into the other packer. Keep both packed bundles alive;
storage witnesses alone cannot detect overwritten contents.

The auto-build CPU regression covers mutating view-returning packers and verifies
both pristine inputs, distinct HT/LL storage, expected packed bytes, unchanged
channel scales and installed HT witnesses under both Graph modes. This is a
storage/dispatch contract test, not native numerical or full-model qualification.
The existing auto reload/offload rejection remains in force.
