# DeepSeek-V4 Channel-FP8：scale 加载与官方归属

28 来源：`7a0e4e84ece0f5a5509c314296a0b7e48fb20d42`（#36）。
目标 Core 已有 V4 / DSpark 模型、CT Linear 与 TP/EP loader；只补兼容接线。

- `ChannelScaleParameters` 在限定 PID/模块的 ContextVar 内暴露 scale lookup alias。
  保留已有显式 `*_scale_inv` 的优先级，不重复注册 Parameter，不替换实例方法。
- 原始 Core loader 继续负责主/草稿模型映射、expert TP/EP 切分和数值；退出/异常时
  恢复 context，并把返回 loaded names 转回真实参数名。普通参数枚举保持不变。
- 量化类只识别 HCU V4 的 Channel FP8、动态 per-token activation、完全匹配的
  专家投影 scheme；Linear、非 deep_gemm MoE 及非匹配配置继续走 Core。
- Core 中间 `deepseek_mtp` 配置只接受 `DeepSeekV4MTPModel`，不误接其他 MTP。
- 主/草稿 subclass 保留 Core 模型算法。本笔不发布 extension 入口；完整模型启用
  依赖后续 DeepEP auto、DSpark 与最终激活特性，不修改 Core 源文件。

`test_dsv4_scale_loader.py` 对真实 Core loader 做小模型 TP/EP 加载契约回归；不是
多种拓扑的整模资格化。2026-12-12 最终 gfx938 TP1/DP8/EP 组合原参数服务通过，
同协议 HumanEval：28 156/164，33 158/164；不把该结果归因于单独 loader 特性。
