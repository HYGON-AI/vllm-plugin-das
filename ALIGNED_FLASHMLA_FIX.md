# Aligned FlashMLA HCU patch 兼容修复

日期：2026-11-26。分支：`feat/kimik31-hisparse`。
当前环境未定义 `$H`，沿用前次报告路径约定，保存在仓库根目录。

## 根因与签名核对

现场判断成立：alignment 将官方模块的实现类替换为
`vllm_hcu.hisparse.upstream.flashmla_sparse` 中的类，而 HCU patch 仍严格要求
旧 wheel 签名，首先拒绝 FP8 方法。后续 backend unavailable / 禁止 dense fallback
是 patch 安装失败后的结果。

用提交前的 patch 与真实 aligned 方法在 CPU 上复现了 FP8 拒绝；仅放行 FP8
后，又复现 BF16 拒绝，因此不能只增加一个 FP8 参数。

| 检查项 | wheel 原生 | aligned 上游 | 本次处理 |
| --- | --- | --- | --- |
| `_fp8_flash_mla_kernel` | `self, q, cache, indices, kernel_metadata` | 另有尾部 `topk_length=None` | 两种签名均接受，并保留该参数 |
| `_bf16_flash_mla_kernel` | `self, q, cache, indices, topk_length=None, actual_num_heads=None` | 另有尾部 `out=None` | 两种签名均接受，并保留调用方输出 buffer |
| `_build_fp8_separate_prefill_decode` | `self, common_attn_metadata, metadata` | 相同 | 保留严格校验，调用原方法 |
| builder `__init__` | `self, kv_cache_spec, layer_names, vllm_config, device` | 相同 | 保留严格校验与参数转发 |
| builder `build` | `self, common_prefix_len, common_attn_metadata, fast_build=False` | 相同 | 保留严格校验与原 metadata 返回类型 |

表中 cache / indices 仅为缩写；实际校验仍使用完整参数名
`kv_c_and_k_pe_cache` / `topk_indices`。

aligned 的 metadata 来自
`vllm_hcu.hisparse.upstream.flashmla_sparse.FlashMLASparseMetadata`，其嵌套
`FP8KernelMetadata` 与 wheel 类型不同，且多了 `chunk_scheduler_metadata`。
兼容层按字段访问，不转换为 wheel metadata 类；测试断言 builder.metadata_cls、
函数类型注解、实际 build 返回值和嵌套 decode metadata 均保留所属模块的真实类型。

## 改动范围

仅修改两个兼容层源文件，另加 CPU 回归与本报告：

- `_common.require_exact_signature()` 增加显式白名单 `optional_positional`。
  未使用该选项的调用仍执行原严格检查；未知参数、参数重排、必选尾参、默认值漂移
  仍然拒绝，且在修改目标类前失败。
- `patch_flashmla_sparse.py` 的 FP8 wrapper 支持省略、显式 None、位置或关键字
  `topk_length`，ROCm 与非 ROCm 路径都保留参数。非空长度使用新的 scheduler，
  与上游方法一致；无长度时复用 metadata 原 scheduler。
- BF16 wrapper 支持 aligned 的 `out`。非 ROCm 转发给原方法；ROCm 使用已有
  HCU 算子后校验 shape/dtype/device 并拷贝至调用方 buffer，与现有
  `flashmla_compat` 的输出 buffer 适配方式一致。`topk_length` 和
  `actual_num_heads` 继续保留。

未修改上游 kernel 文件、算子计算、head padding 规则或 fallback 策略。

## CPU 验证

新增 `tests/runtime_patch/test_hisparse_flashmla_patch.py`，30 项全部通过：

- 按 `install_sparse_backend()` → HCU patch 的顺序，对实际 aligned 类应用与重复
  应用；同时覆盖真实 wheel 方法，确认原调用方式继续可用。
- 使用真实方法体、CPU tensor 和 kernel spy 检查 FP8 参数、scheduler、24→64
  head padding / 裁剪、BF16 长度/head 数、位置及关键字 out、buffer 地址和错误几何。
- 运行真实 aligned builder 的 init/build/分离 decode metadata 方法；仅替换公共
  builder 的设备准备部分，断言实际 metadata 与嵌套类型。
- 对五个 patch 目标的签名漂移检查失败，并断言没有部分安装。

测试禁止 GPU 延迟初始化和当前设备查询；没有启动服务或设备 kernel。
既有 HCU adapter 的 8 项 BF16、mixed metadata、HYV4 guard 与严格签名检查也通过。

```bash
pytest tests/runtime_patch -k "hisparse or sp_moe" -q -rs
# 868 passed, 18 skipped, 3786 deselected, 14 warnings in 43.17s
```

日志：`/tmp/aligned-flashmla-runtime-patch.log`。
没有新增 skip；18 项跳过为 17 项既有 GPU 门控及 1 项 connector 已注册检查。
14 个 warning 为既有 torch JIT deprecation warning。

额外检查发现筛选范围外的既有用例
`test_flashmla_sparse_backend_respects_custom_ops_master_switch[True-native]`
失败：fixture 将无 shape 的 `object()` 当作 q，现有 HCU ops head-padding 路径读取
`q.shape` 时抛 AttributeError。独立进程、不运行新增 fixture 时同样复现；该用例不调用
本次 patch 安装函数。按本次范围约束未扩改，日志为
`/tmp/aligned-flashmla-unrelated-existing-test.log`。

## 待 GPU 验证

请在原 nmz16 / 12L / DP2 TP4 / DSpark ON / ALIGNMENT=1 / 每 rank 4 GiB GPU KV
场景重试。待确认 worker 通过 patch 安装和 sparse backend 选择，随后完成模型/KV
初始化及首个请求的 prefill、DSpark decode；设备编译、实际算子 ABI、精度、graph
与性能仍需 GPU 验证。本次 CPU 通过仅证明上述兼容层调用契约。
