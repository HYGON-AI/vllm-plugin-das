# HY4 Flash PCP4 前缀元数据裁剪

选择 `VARIANT=skip29` 或 `VARIANT=combo29` 重新构建和启动。启动脚本会显式设置 `HCU_HY4_FLASH_SKIP_DENSE_META=1`。切回 fastids 可恢复原有行为。仅为 HY4 Flash、PCP4 EP4、TP1 DP1 PP1 DCP1、无投机或 HiSparse 的生产端准备。沿用原有 FP8 KV 和独立 BF16 prefill 路径。

Core 的 SparseMLACommonMetadataBuilder.build 会为 dense 和 masked MHA 展开上下文行映射。纯 prefill 批中，若最大序列长度严格大于 Core 的 topk_tokens，dense 分支不会执行。若还没有 topk_mask_workspace，masked 分支也不能执行。仅在这两个条件同时满足时跳过该字段。Core 仍通过 fp8_extra_metadata 构造 SWA 和 DSA 实际使用的稀疏分段。短序列、混合批、解码及上述条件不满足的情况均沿用原构造逻辑。

```bash
python3 -B skip_meta/test_gate.py "$ASSEMBLED_SRC"
```

该检查只使用 Python 标准库，验证开关、准入和原参数回退。升级 Core 时需复核 SparseMLACommonMetadataBuilder.build、MLAAttention._use_sparse_mha、SparseMLACommonImpl.masked_mha_workspace_fits 及 FlashMLASparseMetadataBuilder.build 的实现。
