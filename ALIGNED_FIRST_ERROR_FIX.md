# Aligned 起服首错修复

日期：2026-11-26。分支：`feat/kimik31-hisparse`。

当前进程未定义 `$H`，本报告按默认路径保存到仓库根目录：
`/pod/vllm-plugin-das-2801-fork-31pro/ALIGNED_FIRST_ERROR_FIX.md`。

## 根因与复现

用户判断成立。当前 wheel 为
`vllm 0.28.1+dtk2604.torch2110.2609171627.g77acaf`。
`VllmConfig.with_hf_config()` 调用 `vllm.config.utils.replace()`，后者遍历
实例 `__dict__`，逐个通过 `is_init_field()` / `get_field()` 查找 dataclass 字段。
旧 `alignment.prepare_config()` 添加了未声明的实例属性，触发查找失败。
本机 wheel 将 `StopIteration` 包装为 `ValueError: Field ... not found`；
根因与现场调用链一致。

使用提交前的 `prepare_config()` 与真实 wheel 配置类，在 CPU 上分别调用
`replace()`，三处均已复现，异常根因均为 `StopIteration`：

| 实例 | 非 dataclass 字段 |
| --- | --- |
| `VllmConfig` | `num_reprefillable_tokens`、`num_hash_lookahead_tokens` |
| `AttentionConfig` | `hisparse_config` |
| `CacheConfig` | `enable_extensible_kv_cache` |

后两处在独立替换嵌套配置时同样失败，不能只删除两个顶层属性。

## 改动

- 将 aligned 的 attention 参数与两项 lookahead 数值保存到已存在的真实字段
  `VllmConfig.additional_config['hcu_hisparse_alignment']`；保留其他键。
- 将 aligned planner、scheduler、connector、runtime 和 attention 的相关读取
  统一改为 sidecar getter，支持替换和进程序列化后的配置。
- 删除向 `AttentionConfig` 实例添加 `hisparse_config` 的逻辑及类上的占位属性；
  图哈希继续包含 alignment 标记，buffer 几何由 `additional_config` 参与整体哈希。
- 删除向 `CacheConfig` 实例添加 `enable_extensible_kv_cache` 的逻辑；
  上游适配读取不存在的标志时默认 `False`，符合该 wheel 的固定 cache 分配方式。
- 保留 DSpark / DFlash / EAGLE / MTP 原有 lookahead 推导规则，未改 wheel 源码。
  更新涉及的 vendored 文件哈希记录。

## CPU 验证

新增 `tests/runtime_patch/test_hisparse_config_replace.py`，9 项全部通过。
使用真实 `VllmConfig` / `AttentionConfig` / `CacheConfig` 与 wheel 的
`replace()`、`with_hf_config()`；仅替换模型发现、下载、引擎初始化和模型验证辅助方法，
不替换 dataclass 字段查找或配置替换实现。测试禁止 GPU 延迟初始化和设备查询。

覆盖无投机、DSpark、EAGLE3、多模块 MTP，验证顶层和嵌套配置替换、pickle 往返、
重复 `prepare_config()`、既有 additional_config 键保留、实例字典键均为真实字段，
以及设备 buffer 参数变化会改变真实 `VllmConfig.compute_hash()`。

```bash
pytest tests/runtime_patch/test_hisparse_config_replace.py -q
# 9 passed

pytest tests/runtime_patch -k "hisparse or sp_moe" -q -rs
# 838 passed, 18 skipped, 3786 deselected in 43.67s
```

完整日志：`/tmp/aligned-first-error-runtime-patch.log`。
没有新增 skip；新增回归全部执行。18 项跳过中，17 项为既有 GPU 显式启用门控，
1 项为 connector 已在当前进程注册。另有 14 个既有 torch JIT deprecation warning。

## 仍待 GPU 验证

本次未启动 GPU 服务或执行设备推理。请在原 nmz16 场景重试：12L、DP2/TP4、
DSpark ON、每 rank 4 GiB GPU KV、MML 200k，保留原 ALIGNMENT / RESIDENCY /
DEVICE / GATHER 环境开关及 `implementation=upstream`、`host_pool_gib=12`、
`device_buffer_size=16384`。

待确认所有 worker 通过 `load_model` / `with_hf_config()` 并完成 KV 初始化，
随后验证首个请求的 prefill 与 DSpark decode、各 rank 参数一致性。
CPU 通过不代表已验证起服、容量、设备精度、性能或现有其他 GPU 路径问题；
本次改动仅处理配置字段污染首错。
