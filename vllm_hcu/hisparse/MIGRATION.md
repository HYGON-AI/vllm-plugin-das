# HiSparse → HCU 迁移说明（夜间任务 3 第一版）

## 2026-11-26 自审更正

[CODE_AUDIT_AFTER_ALIGNMENT.md](../../docs/CODE_AUDIT_AFTER_ALIGNMENT.md) 记录了未修的
Critical C01（resident KV writer 未接线）与 High H06（部分 DMA 失败缺 fence/descriptor 协议）。
后文“已实现/已对齐”仅可作为历史移植清单；不能据此推论生产闭环正确或可起服。
七项明确局部缺陷已加 CPU 回归修复，设备结论仍为 **GPU 未验证**。


## 2026-11-26 当前入口：上游 PR #67262 对齐

当前实现和限制见 [HISPARSE_ALIGNMENT.md](../../docs/HISPARSE_ALIGNMENT.md)。
`10e9819` 移植固定上游 SHA `88fb108cbf826876a845fc8d182b3195a847743f` 的
完整 manager/planner/coordinator/runtime/worker/index-group/DSA 依赖；
`b72a7bd` 提供 wheel import hook、真实服务 factory、native spec/metadata 适配、
KDA+DSA packing、prefix lookahead 和 forward 前 residency 发布。
`VLLM_HCU_HISPARSE_ALIGNMENT=1` 必须在 vLLM 导入前设置，connector 配置示例见上述文档。

四个算子有 torch 参考实现、Triton 实现与插件注册，优先使用 wheel 原生符号。
对齐模式使用 `upstream/` 的真实 allocator 和 stream/event/DMA worker，
不使用历史章节中的 CPU-only executor 或 manager sentinel。

最终代码 `91f2f2a`：指定测试 **818 passed, 19 skipped, 3757 deselected**；新增对齐测试 **54 项通过**。
checkpoint 后 prefill out ABI、dtype registry、prefix policy、旧 gather 隔离、packed block、
factory speculative 参数初始化均已修正并逐项提交，完整记录见对齐文档。
**GPU 未验证；所有设备路径 UNTESTED ON DEVICE。** 已写实现、已测语义和待验证项
在对照表分别标注。下文为历史里程碑记录，旧“缺失/后续移植”描述不代表当前入口。

参考实现：vLLM main 分支
- `vllm/v1/hisparse/{backend,binding,block_pool,coordinator,layout,runtime,types}.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/hisparse/{connector,worker,stats}.py`
- 设计文档 `docs/design/hisparse.md`

## 1. 已落地（本包，CPU 可验证）

| 文件 | 内容 | 状态 |
|---|---|---|
| `types.py` | 上游 dataclass 原样 vendored（页面传输/行镜像/residency 更新/命令） | ✅ 可测 |
| `block_pool.py` | `SharedEventQueueBlockPool`（事件队列委托给 owner） | ✅ 可测 |
| `compat.py` | 0.28.1 缺失的 7 个 helper 的兜底实现（见下表） | ✅ 可测 |
| `backend.py` | `HiSparseBackend` 合约 + `HCUHiSparseBackend` 骨架（pin/unpin、capture 判定、`swap_blocks_batch` torch 兜底；数据面显式 `NotImplementedError`） | ✅ 可测 |
| `stats.py` | 上游连接器统计/Prometheus 指标（`HiSparseKVConnectorStats` / `HiSparsePromMetrics`）；仅 `histogram_buckets` 走 compat 兜底 | ✅ 可测 |
| `platforms/hcu.py` | `HCUPlatform.get_hisparse_backend_cls()` 平台钩子（wheel 缺 hisparse 核心时返回 None） | ✅ 可测 |
| `tests/runtime_patch/test_hisparse_{compat,stats,platform_hook}.py` | 上述模块的 CPU 单测（共 **33 passed**，nmz16 worktree） | ✅ |

## 2. 对 0.28.1 wheel 的 API 缺口（`hisparse_gap_check.py` 实测）

| 上游依赖 | 0.28.1 状态 | 本次处理 |
|---|---|---|
| `vllm.v1.hisparse.*`（7 个模块） | **整个包不存在** | 本包 vendored 核心 + 后续分阶段移植 |
| `vllm.v1.core.single_type_kv_cache_manager.HiSparseHotManager` | 缺 | `compat.hi_sparse_hot_manager_cls()` 返回 None → `check_available()` 明确报错 |
| `vllm.v1.attention.backends.mla.index_group.HiSparseMLAIndexGroup` | 模块缺 | 同上 |
| `vllm.v1.core.kv_cache_planning`（`get_kv_cache_groups` 等） | 模块缺 | 需 wheel 侧移植（layout 依赖） |
| `vllm.v1.metrics.buckets` | 模块缺 | `compat.histogram_buckets` 兜底 |
| `vllm.utils.host_memory`（pin/unpin/ranges） | 模块缺 | `compat` 兜底（pinned tensor 校验 / IPC 报错） |
| `vllm.forward_context.in_piecewise_cudagraph` | 缺 | `compat.in_piecewise_cudagraph`（forward context + `CUDAGraphMode`） |
| `vllm.v1.attention.backend.max_decode_query_len` | 缺 | `compat.max_decode_query_len` 兜底 |
| `vllm.config.kv_transfer.hisparse_host_pool_gib` | 缺 | `compat.hisparse_host_pool_gib`（从 `kv_connector_extra_config` 解析） |
| `vllm.v1.worker.block_table.BlockTables` | 模块缺 | 改用 `vllm.v1.worker.gpu.block_table.BlockTables`（存在） |
| `SupportsHMA` / `KVCacheBlockCopy` / `SharedOffloadRegion` / `KVCacheLayout` | **存在** | 无需处理 |

## 3. 数据面缺口

上游 4 个 CUDA C++ 算子（`torch.ops._C_cache_ops`）无 HCU 对应：
`hisparse_resolve_residency`、`hisparse_invalidate_written_slots`、
`hisparse_gather_plan`、`hisparse_gather_compact`。

迁移选项（按代价排序，夜里先不选）：
1. **Triton 移植**（推荐）：4 个算子都是 gather/scatter + 位图，gfx938 Triton 可覆盖；
   用 `torch.compile`/单测对齐上游语义；
2. torch 兜底（可先跑通控制面，性能待优化）：本包 `swap_blocks_batch` 已是这种形态；
3. 等 wheel 升级到自带 hisparse 的版本（最省事，但依赖 DTK/torch 版本矩阵）。

## 4. 分阶段计划

| 阶段 | 内容 | 依赖 | 预估 |
|---|---|---|---|
| P0 ✅ | compat + types + block_pool + backend 合约 + CPU 单测 | 无 | 0.5 天 |
| P1 | vendor `layout.py` + `binding.py`，把 `KVCacheGroup/KVCacheConfig` 扩展点做成 plugin 侧 patch（`patch_hisparse_kv_cache.py`） | wheel 侧 patch 框架 | 1–2 天 |
| P2 | vendor `coordinator.py` + `runtime.py`（控制面），用 torch 兜底数据面跑通单 rank 冒烟 | P1 + host 内存 | 2–3 天 |
| P3 | `connector.py`/`worker.py` 接入 `--kv-transfer-config`，8 卡单节点跑通 + 精度/一致性验证 | P2 + GPU | 2 天 |
| P4 | Triton 数据面替换 + 性能对标（host_pool_gib 8/16、TTFT/TPOT/吞吐） | P3 | 2–3 天 |

## 5. 风险

- **不支持共享 host pool**：0.28.1 无 `host_registration_ranges`，TP 各 rank 私有 host 池 →
  主机内存 ×TP；`supports_shared_host_pool=False` 已标注。
- **MLA/DSA 路径耦合**：`HiSparseMLAIndexGroup`/hot manager 缺失意味着 attention backend 与
  KV cache manager 都要 patch；K3.1 的 DSA + KDA 混合层会显著放大 P1/P2 工作量。
- **不建议在本分支动 wheel**：迁移落地前所有 wheel 侧改动必须走 `vllm_hcu/patch/` 且带开关。

## 6. Wheel 0.28.1 侧打点清单（P1/P2 用，实测 file:line）

| 上游能力 | 0.28.1 落点 | 迁移做法 | 风险 |
|---|---|---|---|
| KV cache 分组/规划（`kv_cache_planning`） | `vllm/v1/core/kv_cache_utils.py:1611 get_kv_cache_config_from_groups` / `:2518 get_kv_cache_configs` / `:1083 _pool_bytes_per_block` | plugin patch 包一层：在分组前注入 HiSparse resident/hot/indexer 组，host_num_blocks 从 `compat.hisparse_host_pool_bytes()` 算 | 高：组结构变更影响所有 kvcache 计算公式 |
| KV cache manager（`HiSparseHotManager`） | `vllm/v1/core/single_type_kv_cache_manager.py:43 SingleTypeKVCacheManager` / `:2150 get_manager_for_kv_cache_spec` | 新增 `HiSparseHotManager(SingleTypeKVCacheManager)` + 在 `get_manager_for_kv_cache_spec` 分支注册 | 中：manager 接口稳定（allocate/free/get_num_common_prefix_blocks） |
| 事件队列共享（`SharedEventQueueBlockPool`） | `vllm/v1/core/block_pool.py:194 kv_event_queue` / `:836 take_events` | 已在 `block_pool.py` vendored，直接可用；需确认 0.28.1 `BlockPool.__init__` 不写死队列 | 低 |
| Connector 基类 / HMA | `vllm/distributed/kv_transfer/kv_connector/v1/base.py:85 SupportsHMA` / `:450 get_num_new_matched_tokens` / `:511 build_connector_meta` | 直接继承；`SupportsHMA` 存在 → 可声明 HMA 能力 | 低 |
| Scheduler 集成 | `vllm/v1/core/sched/scheduler.py:1360 KVConnectorBlockState` 附近 | HiSparse 的 residency 更新要在这里下发，需 patch `update_from_output`/`_update_after_schedule` | 中 |
| KV cache 分配 | `vllm/v1/worker/gpu_model_runner.py:7439 allocate_kv_cache` | `prepare_kv_cache_views` 钩子在这里调用；resident/hot 组共享 HMA 视图 | 中 |
| BlockTables | `vllm/v1/worker/gpu/block_table.py:17 BlockTables` | 上游 `worker/block_table.py` 路径不存在，导入改写即可 | 低 |
| Attention backend（`HiSparseMLAIndexGroup`） | `vllm/v1/attention/backend.py:59 AttentionBackend` / `:370 AttentionMetadata`；MLA 实现在 `v1/attention/backends/mla/`（aiter_triton_mla/flashmla/...） | 新增 index-group 抽象并在 MLA backend 建 group；HCU 侧 MLA backend 由插件已有 patch 接管 | 高：MLA/DSA 路径是 K3.1 主路径 |
| 共享 host 池（`SharedOffloadRegion`） | `vllm/v1/kv_offload/cpu/shared_offload_region.py:66` | 存在；但 HCU 无 host registration → `supports_shared_host_pool=False` | 中 |
| `host_pool_gib` 配置解析 | `vllm/config/kv_transfer.py:23 KVTransferConfig` | 由 `compat.hisparse_host_pool_gib()` 兜底，无需改 wheel | 低 |

结论：**P1 必须动 wheel 的 kv_cache group/planning + manager 注册两处**，其余可用 "vendored 模块 + patch 钩子" 完成；
这也是为什么夜里把 P0（compat/合约/数据类）先落地——它让 P1 的 patch 代码有可测的依赖面。

## 7. P1 可行性复核（22:05，对 wheel 0.28.1 实测）

原以为 P1 完全被 wheel 卡住，实测后发现 0.28.1 wheel（OpenDAS 定制版）已经有较新的 KV 管理框架：

| 能力 | 0.28.1 状态 | 对 P1 的影响 |
|---|---|---|
| `KVCacheSpecRegistry` / `@register_kv_cache_spec` / `KVCacheSpecRegistry.get_manager_class` | **存在**（`get_manager_for_kv_cache_spec` 走 registry） | ✅ 可用注册方式注入 `HiSparseHotManager`，不必改 `get_manager_for_kv_cache_spec` 本体 |
| `SingleTypeKVCacheManager` 构造签名 | `(kv_cache_spec, block_pool, enable_caching, kv_cache_group_id, scheduler_block_size, dcp/pcp_world_size, needs_kv_cache_zeroing, max_admission_blocks_per_request)` | 与上游差一个 `KVCacheGroup` 包装层，需要 shim |
| `ManagerConfig` / `Params` / `KVCacheGroup` | **MISSING** | 上游 `HiSparse*Manager` 依赖这三者 → 需要 plugin 侧 shim（`SimpleNamespace` 式适配）或改写上游 trio |
| `KVCacheGroupSpec` | 存在（`layer_names`/`kv_cache_spec`/`is_eagle_group`/`enable_kv_transfer`） | 可作为 `KVCacheGroup` 的替身 |
| manager 方法面 | 已有 `finalize_partial_tail_offload` / `take_pending_boundary_state_offloads` / `pop_blocks_for_free` / `reachable_block_mask` 等 offload/HMA 相关方法 | ✅ 说明该 wheel 已回移了部分 offload 基础设施，P1 工作量比预估小 |

结论：P1 不再是"整层缺失"，而是**一个 manager shim 层 + sketch spec 注册 + 3 个上游 manager 类的适配**；
若要继续，建议先写 `vllm_hcu/hisparse/manager_shim.py`（提供 KVCacheGroup/ManagerConfig/Params 的最小替身）
再用 CPU 单测驱动上游 3 个 manager 的逻辑，最后接 connector。属于下一阶段（1–2 天），今晚不做。

## 8. P1 第一步已落地：hot-page spec + manager 注册（22:35）

| 文件 | 内容 | 状态 |
|---|---|---|
| `hot_page.py` | `HiSparseHotPageSpec`（host-page 尺寸的 KVCacheSpec，设备占用 0）+ `HiSparseHotManager`（注册进 wheel 的 `KVCacheSpecRegistry`，prefix 查询保守 miss，设备 lease 分配显式 NotImplementedError）+ `register_hot_page_spec()`（先 `_ensure_registered()` 再注册，幂等） | ✅ 可测 |
| `tests/runtime_patch/test_hisparse_hot_page.py` | spec 属性、registry 解析、factory 选择 manager、prefix/lease 行为 | ✅ |

关键发现（写进代码注释）：wheel 的 `get_manager_class()` 会懒触发 `register_all_kvcache_specs()` 重建注册表，
**必须先 `_ensure_registered()` 再 `register()`**，否则 plugin 注册项会被覆盖丢掉。
`get_manager_class` 接收 **spec 实例**（不是类）；传类会沿 `type` 的 MRO 查到 None。

下一步（P1 剩余）：manager shim（KVCacheGroup/ManagerConfig/Params 替身）→ 移植上游
`HiSparseSourceManager/HotManager/ResidentManager` 的 lease/residency 逻辑 → 接 coordinator。

## 9. P1 第二步：manager shim 层（22:55）

| 文件 | 内容 | 状态 |
|---|---|---|
| `manager_shim.py` | 上游 3 个 manager 依赖的 `KVCacheGroup`/`ManagerConfig`/`Params` 最小替身：`HiSparseCacheGroup`（可由 wheel `KVCacheGroupSpec` 构造）、`HiSparseManagerParams`、`HiSparseManagerConfig`；`manager_ctor_kwargs()`/`build_manager()` 把替身映射到 wheel manager 构造参数；host 尺寸计算显式 `NotImplementedError`（不猜） | ✅ 7 tests |
| `tests/runtime_patch/test_hisparse_manager_shim.py` | group_spec→shim、params/config、ctor kwargs、按注册 class 构造 manager、缺 class 报错 | ✅ |

全套 hisparse CPU 测试：**49 passed**。
下一步（P1 剩余）：把上游 `HiSparse{Source,Hot,Resident}Manager` 的 lease/residency 逻辑移植到 shim 之上
（需要同时移植 coordinator 的 residency 状态机；预计 1–2 天，且需 GPU 做 serving 验证）。


## 10. P2 预研：residency 状态机（23:50 / 次日 00:00）

| 文件 | 内容 | 状态 |
|---|---|---|
| `residency.py` | `PageState`（RESIDENT/SPILLING/HOST/RESTORING）+ `PageRecord` + `ResidencyTracker`：register/touch、active-tail 固定（最新 N 页不 spill）、最旧+dirty 优先的 spill 计划（带预算）、spill→host、host→restoring→resident 迁移（非法迁移显式报错）、直接驱逐。数据搬运仍留 backend，本模块只决定"搬谁" | ✅ 8 tests |
| `tests/runtime_patch/test_hisparse_residency.py` | 注册/触达、active-tail、spill 顺序与预算、dirty 优先、迁移错误、restore 循环、直接驱逐、预算 0 | ✅ |

全套 hisparse CPU 测试：**57 passed**（`PYTHONPATH=/pod/workspace/wt_hisparse pytest tests/runtime_patch/test_hisparse_*.py`，
nmz16 `lwc-kimik31-test` 容器实测 2026-11-24 12:05）。

下一步（P2 其余）：把上游 `HiSparse{Source,Hot,Resident}Manager` 的 lease/residency 逻辑接到
`residency.py` + `manager_shim.py` 之上 → 再写 `coordinator.py`（控制面）→ torch 兜底数据面跑单 rank 冒烟；
之后才是 P3 connector/worker + 8 卡 serving 验证、P4 Triton 数据面。


## 11. 上游参考源码快照（2026-11-24 12:25，经本地 7897 代理抓取 vLLM main）

本地归档目录：`analysis_pr/31pro_task/bash_dir/TASK-001/reference/upstream_hisparse/`

| 上游文件 | 行数 | 本包对应 | 状态 |
|---|---|---|---|
| `vllm/v1/hisparse/types.py` | 29 | `types.py` | ✅ 已 vendored |
| `vllm/v1/hisparse/block_pool.py` | 20 | `block_pool.py` | ✅ 已 vendored |
| `vllm/v1/hisparse/backend.py` | 102 | `backend.py` | ✅ 合约已移植（数据面留 NotImplementedError） |
| `vllm/v1/hisparse/layout.py` | **484** | `layout.py`（待建） | ⬜ P1 剩余 |
| `vllm/v1/hisparse/binding.py` | **446** | `binding.py`（待建） | ⬜ P1 剩余 |
| `vllm/v1/core/single_type_kv_cache_manager.py` 中：`HiSparseSourceManager`(2821-2980, ~160L)、`_HiSparseAuxiliaryManager`(2981-3017)、`HiSparseHotManager`(3018-3143, ~126L)、`HiSparseResidentManager`(3144-3386, ~242L) | ~560 | shim 之上移植 | ⬜ P1 剩余 |
| `vllm/v1/attention/backends/mla/index_group.py` 中 `HiSparseMLAIndexGroup`(165-324, ~160L) | 352 总 | 待移植 | ⬜ P1/P2 |
| `vllm/v1/hisparse/coordinator.py` | **1072** | 待移植 | ⬜ P2 |
| `vllm/v1/hisparse/runtime.py` | **1218** | 待移植 | ⬜ P2 |
| `kv_connector/v1/hisparse/connector.py` | 379 | 待移植 | ⬜ P3 |
| `kv_connector/v1/hisparse/worker.py` | 934 | 待移植 | ⬜ P3 |
| `kv_connector/v1/hisparse/stats.py` | 194 | 已移植（`stats.py`） | ✅ |

剩余移植量合计 **≈ 5.2k 行**（P1 剩余 ~1.1k，P2 ~2.3k，P3 ~1.3k，P4 Triton 4 算子另计）。
抓取方式（可复现）：
```powershell
Invoke-WebRequest -Proxy http://127.0.0.1:7897 `
  -Uri https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/hisparse/layout.py
```
（GitHub API 走代理会 403，raw.githubusercontent 直连可用。）

下一步顺序：`layout.py`（大量 wheel 缺失依赖 → 全部经 `compat.py` 兜底）→ `binding.py` →
3 个 manager（基于 `manager_shim.py` + `residency.py`）→ `index_group` → P2 coordinator/runtime。


## 12. P1 前置：KV-cache 布局原语 vendored（2026-11-24 12:55）

上游 `layout.py` 依赖的 KV-cache 接口在 0.28.1 wheel 上缺口如下（实测 `vllm/v1/kv_cache_interface.py`，53KB）：

| 上游符号 | wheel 状态 | 处理 |
|---|---|---|
| `KVCacheSpec` / `AttentionSpec` / `FullAttentionSpec` / `MLAAttentionSpec` / `compute_layout_strides` / `KVCacheTensor` / `KVCacheGroupSpec` / `KVCacheConfig` | ✅ 存在 | 运行时直接用 wheel 版本 |
| `KVCacheLayout`（`vllm/v1/kv_cache_layout.py`） | 视版本而定 | import-first，缺失时 vendored（enum 与 5 个属性全保真） |
| `SparseCacheRole` / `KVCacheGroupRole` | ❌ 缺 | vendored（StrEnum，值同上游） |
| `HiSparsePageSpec` / `HiSparseHotPageSpec` | ❌ 缺 | vendored（page_size/对齐/`has_layer_views=False`） |
| `KVCacheTensor`（字节布局版） | 构造字段与上游不同 | vendored 纯字节版本（size/layers/layer_stride/block_stride/offset/host_resident） |
| `KVCacheLayerConfig` / `KVCacheGroup` / `HiSparseLayout` | ❌ 缺 | vendored 子集：纯字段与 `page_size_bytes`/`from_layers`/`layer_names`/`distinct_specs` 可用；依赖 manager registry 的方法（max_allocated_blocks_per_request / block_table_width 等）显式 `NotImplementedError` 并指向 P1-remainder |

文件 `kv_cache_compat.py`（约 350 行，纯 CPU）+ `test_hisparse_kv_cache_compat.py`（**26 tests**：layout 枚举属性、page spec、
block-table 宽度对齐、shape/strides 数学、group 组装与校验、tensor 校验、sparse-role 判定）。

全套 hisparse CPU 测试：**83 passed**（57 + 26），nmz16 `lwc-kimik31-test` 容器实测 2026-11-24 12:57，未占卡。

下一步：用这些原语把上游 `layout.py` 的纯函数部分（suffix、source/indexer 分区、host pool 字节、
分组排布）移植成 `vllm_hcu/hisparse/layout.py`；`binding.py` 随后（数据面继续走 torch 兜底/NotImplemented）。


## 13. P1 第一部分：layout 主机池 sizing 移植（2026-11-24 13:05）

`layout.py`（本包）移植上游 `vllm/v1/hisparse/layout.py` 中**纯 CPU 算术**部分：

| 上游符号 | 本包 | 说明 |
|---|---|---|
| `HISPARSE_HOT_SUFFIX` / `HISPARSE_RESIDENT_SUFFIX` / `_INDEXER_PAGE_ALIGNMENT` | ✅ | 与 `compat` 保持同值 |
| `_is_sparse_spec` / `get_hisparse_source_layers` / `_partition_hisparse_specs` | ✅ | 含 DeepSeek-V4 拒绝、dense spec 拒绝、source/indexer 缺失报错 |
| `get_hisparse_host_pool_bytes` | ✅ | 经 `compat.hisparse_host_pool_gib`（缺失/非法值报错） |
| `use_shared_hisparse_host_pool` | ✅ | **HCU 恒 False**（`compat.host_registration_ranges() is None`，无 host registration；host 内存 ×TP） |
| `get_hisparse_host_block_stride` | ✅ | per-rank = page size；shared 时按 2MiB 对齐（HCU 不走） |
| `size_host_pool` / `min_host_blocks` / `logical_host_block_bytes` / `gqa_source_specs` | ✅ | 上游 `create_hisparse_layout` 的核心 sizing 数学（含 max_model_len 最小块数校验与"increase host_pool_gib"报错） |
| `create_hisparse_layout` | ✅ | 仅 host 池 sizing + 分组归类；组装配另计 |
| `get_hisparse_kv_cache_groups` / `get_hisparse_page_layer_configs` / `get_hisparse_kv_cache_config` | ⬜ 抛 `HisparseLayoutUnavailable`（NotImplementedError 子类，附 P1/P2 指针） | 依赖 wheel `kv_cache_planning` + 3 个 manager（0.28.1 缺） |
| `_build_hisparse_kv_cache_tensors` / `get_hisparse_steady_state_concurrency` | ⬜ 未移植 | 依赖 `KVCacheConfig` 扩展字段与 manager 方法（P2/P3） |

测试：`test_hisparse_layout.py` **22 tests**（host_pool 字节/缺省/非法、block stride、shared 池禁用、
source/indexer 分区、DeepSeek-V4 拒绝、GQA/MLA 逻辑块字节、min_host_blocks、sizing 成功/预算不足、
layout 单 host 组校验、未移植步骤抛错）。

全套 hisparse CPU 测试：**105 passed**（83 + 22），nmz16 容器实测 2026-11-24 13:07，未占卡。


## 14. P1 第二部分：binding 决策逻辑移植（2026-11-24 13:20）

`binding.py`（本包）移植上游 `vllm/v1/hisparse/binding.py` 中**纯决策逻辑**部分：

| 上游符号 | 本包 | 说明 |
|---|---|---|
| `_largest_exact_kernel_block_size` | ✅ `largest_exact_kernel_block_size` | 多 backend 的 exact kernel page 交集 ∩ block_size 整数倍，取最大；无可选时回退 block_size |
| `select_common_block_size`（wheel helper） | ✅ `_select_common_block_size` | wheel 无此 helper，按"交集 ∩ 整除关系"实现；backend 不暴露 API 时回退 scheduler block size |
| `fit_mamba_blocks_to_attention` | ✅ | Mamba 块收缩到 attention 块 lcm 的最大因子（含 prefix-caching 关闭/no-mamba/无 attention 尺寸等 no-op 分支；重建 Mamba spec 时保留 `is_draft`） |
| `resolve_hisparse_specs` | ⚠️ 部分 | 稀疏层筛选、单一 scheduler block 校验、每层 backend 存在性、公共 block size、indexer exact kernel page 全部完成；最后一步 `get_hisparse_page_layer_configs` 需要 HiSparse manager configs（0.28.1 缺）→ 抛 `HisparseLayoutUnavailable`（消息含已解析的 scheduler/indexer block size） |
| `allocate_hisparse_kv_caches` / `init_hisparse_kv_cache` | ⬜ 抛 NotImplementedError（P3 指针） | 需要 `HiSparseHostPool`/`allocate_kv_cache`/`BlockTables` |
| `_mamba_prefill_checkpoint_alignment` | ✅ compat 兜底 | wheel 有则用，否则按 0 处理（step=lcm(gcd,1)） |

测试：`test_hisparse_binding.py` **17 tests**（kernel block size 交集/回退/非 int 过滤、mamba 判定、
mamba 收缩/不变/关闭缓存/no-op/非法层、resolve 的 no-op/混合块/缺 backend/manager 缺口、
select_common_block_size 回退与无解、未移植步骤抛错）。

全套 hisparse CPU 测试：**122 passed**（105 + 17），nmz16 容器实测 2026-11-24 13:22，未占卡。

### 任务三当前状态（P1 已到"决策逻辑就绪、装配缺 wheel 能力"的边界）
已完成：P0 全部、P1 的可移植部分（hot-page spec/manager 注册、manager shim、residency 状态机、
kv_cache 布局原语、layout host 池 sizing、binding 决策逻辑）。
剩余（都需要 P1-remainder 的 wheel 侧能力或 GPU）：
1. 3 个 manager 的 lease/residency 逻辑（依赖 wheel manager registry 的 Params/block table 接口）；
2. `get_hisparse_page_layer_configs` / 组装配（依赖 manager configs）；
3. P2 coordinator/runtime 控制面（上游 2290 行）；
4. P3 connector/worker + 8 卡 serving 一致性验证；
5. P4 Triton 数据面 4 算子 + 性能对标。


## 15. P1-remainder 第一步：page lease 层（2026-11-24 13:35）

上游 `HiSparse{Source,Hot,Resident}Manager` 的 lease 语义（某一步租用的 block 不得在其下层被 spill）
在 0.28.1 wheel 的 `SingleTypeKVCacheManager` 里不存在，本包用 `lease.py` 复现该记账层：

| 能力 | 实现 |
|---|---|
| 页生命周期 | `register`/`touch`（容量上限校验） |
| lease | `acquire(page, step, dirty)`（必须 RESIDENT，pin+1，刷新 LRU）/ `release`（无 lease 报错） |
| spill 安全 | `plan_evictions(budget, step)` 把 pinned 集合传给 `ResidencyTracker.plan_spill`，**被租页永不被选**；`complete_spill` 校验状态 |
| 恢复 | 结合 `residency.begin_restore/complete_restore`，恢复后可再 acquire |
| 指标 | `stats()`：capacity/known/resident/pinned/host/spilling/restoring/acquires/releases/rejected |

测试：`test_hisparse_lease.py` **14 tests**（容量/lease 计数/无 lease 释放/非 RESIDENT 拒绝/LRU 刷新/
被租页不 spill/预算 0/noop/restore 后 acquire/stats/拒绝计数）。

全套 hisparse CPU 测试：**136 passed**（122 + 14），nmz16 容器实测 2026-11-24 13:37，未占卡。

下一步（仍需 wheel 侧能力或 GPU）：
1. 把 lease 层接到 3 个 manager（需要 wheel `SingleTypeKVCacheManager.Params`/block-table 接口）；
2. `get_hisparse_page_layer_configs` + 组装配（依赖 manager configs）；
3. P2 coordinator/runtime（上游 2290 行）、P3 connector/worker + 8 卡验证、P4 Triton 数据面。


## 16. P1-remainder 第二步：manager 策略层（2026-11-24 14:00）

上游三个 manager（`HiSparseSourceManager/HotManager/ResidentManager`）继承 wheel 的
`SingleTypeKVCacheManager` 并依赖 0.28.1 缺失的 `KVCacheGroup/ManagerConfig/Params`。本包不伪造 wheel 类，
而是把三者**实际执行的策略**抽成 `managers.py`（纯算术，CPU 可测），供 layout/binding 与未来 wheel 接线共用：

| 策略 | 关键规则 | 来源 |
|---|---|---|
| `SourceManagerPolicy` | 每个 computed page 配 1 个 host block（`cdiv(max_model_len, block_size)`）；prefix-cacheable；retains longer hits；block-table 对齐 128 | upstream 2821-2980 |
| `HotManagerPolicy` | 设备热区一次定容：`blocks_per_request = cdiv(device_buffer_size, block_size)`；**不参与 prefix cache** | upstream `HiSparseHotManager.config(blocks_per_request=cdiv(config.device_buffer_size, gpu_block_size))` |
| `ResidentManagerPolicy` | admission 需要整请求页数 `cdiv(mml, block)`；**稳态只保留 `ACTIVE_TAIL_PAGES(=2)`** | upstream `get_hisparse_steady_state_concurrency` 的 `min(required, ACTIVE_TAIL_PAGES)` |
| 辅助 | `cdiv`、`build_page_manager_policies(device_buffer_size, block_size)`、`max_allocated_blocks_per_request(policy, ...)` 统一调用 | — |

测试：`test_hisparse_managers.py` **17 tests**（cdiv 取整/异常、source host 页数与对齐、hot 定量与
`device_buffer` 推导、resident admission vs 稳态 tail、策略构建、统一 helper 与非法对象）。
全套 hisparse CPU 测试：**153 passed**，nmz16 容器实测 2026-11-24 14:02，未占卡。

至此**P1 所有 CPU 可移植面已全部落地**；剩余工作都必须 wheel 侧能力或 GPU：
① 把策略接到 wheel manager（需 Params/block-table 接口）；② 组装配 `get_hisparse_page_layer_configs`；
③ P2 coordinator/runtime；④ P3 connector/worker + 8 卡 serving 验证；⑤ P4 Triton 4 算子 + 性能对标。


## 17. GPU 冒烟：hisparse connector 接线边界（2026-11-24 14:05，nmz16）

目的：在 nmz16（8 卡，12 层配置）上实际把 HiSparse connector 接进 `--kv-transfer-config`，验证当前迁移状态
是"干净失败"而不是"静默降级"。

操作：`KIMI3_KV_TRANSFER='{"kv_connector":"HiSparseConnector","kv_role":"kv_both",
"kv_connector_extra_config":{"host_pool_gib":8}}' bash /tmp/start_r0.sh 721792 current 0`

结果（起服 ~10s 内失败，GPU 未真正占用）：
```
pydantic_core._pydantic_core.ValidationError: 1 validation error for VllmConfig
  Value error, Unsupported connector type: HiSparseConnector
```
⇒ **符合预期边界**：0.28.1 wheel 的 `KVConnectorFactory` 没有注册 `HiSparseConnector`（P3 才提供），
配置阶段即报错，不会静默跑成错误路径。清理后 `procs=0`、GPU 0%。

结论（任务三当前状态）：
- ✅ P0 全部；P1 的 CPU 可移植面 **全部落地**（types/block_pool/compat/backend/stats/hot_page/manager shim/
  residency/kv_cache 布局原语/layout sizing/binding 决策/managers 策略/lease 层），**153 CPU tests**；
- ⬜ 剩余全部依赖 wheel 侧能力或 GPU：① 策略接 wheel manager（需 Params/block-table 接口）；
  ② `get_hisparse_page_layer_configs`/组装配；③ P2 coordinator(1072L)/runtime(1218L)；
  ④ P3 connector(379L)/worker(934L) + 8 卡 serving 一致性；⑤ P4 Triton 4 算子 + 性能对标。


## 18. P2 第一批：runtime 可移植切片（2026-11-24 14:20）

`runtime.py`（本包，约 470 行）移植上游 `vllm/v1/hisparse/runtime.py` 的 CPU 可测部分：

| 上游符号 | 本包 | 说明 |
|---|---|---|
| `is_hisparse_decode_batch` / `is_hisparse_group_prefetch_batch` | ✅ | duck-typed attn_metadata 判定 |
| `_get_max_swap_rows` | ✅ `max_swap_rows` | `min(max_num_batched_tokens, max_num_seqs * max_decode_query_len)` |
| `PagedCacheView.bind` | ✅ | as_strided 分页视图（连续/跨行两种布局 + 对齐校验） |
| `ResolvedHiSparseConfig.from_vllm_config` | ✅ | `device_buffer_size` 默认 `(max_q+1)*top_k`、int16 slot 上限、块对齐告警、`eager_host_mirror` |
| `check_hisparse_host_memory` | ✅ | psutil 95% 可用内存门限 |
| `allocate_pinned_host_pool` | ✅（**HCU 适配**） | 页对齐（4096）精确尺寸分配；请求 pin 但本栈无 host registration 时**降级为 pageable 并回报 `pinned=False`**（不静默、不崩溃，P3 需在硬件上复核异步拷贝语义） |
| `HiSparseHostPool` / `get_hisparse_host_pool` / `drop_hisparse_host_pool` | ✅（per-rank 路径） | 单 backing 复用、尺寸变化报错、release 释放；shared-host-pool 路径留 P3（HCU 不支持共享池） |
| `hisparse_prefill_staging_remap` / `hisparse_staging_block_capacity` / `build_hisparse_prefill_staging_plan` / `HiSparsePrefillStagingPlan` | ✅ | 逐行对照上游（含 null block 保 0、compact rank、-1 padding、scratch scatter、gpu_row_ids 字段） |
| `HiSparseRuntime` / `HiSparseIndexGroup` / `HiSparseCacheHandle` / `HiSparseSlotInvalidator` / shared region / Triton residency kernels | ⬜ 构造即抛 NotImplementedError（P2/P3 指针） | 需要 index-group/worker 接口与数据面算子 |

测试：`test_hisparse_runtime.py` **26 tests**（batch 判定、max_swap_rows、paged view 两种布局与对齐错误、
config 默认/过小/int16/对齐告警/eager flag、host 内存门限、pinned 池降级与对齐、pool 复用与注册表生命周期、
staging capacity/remap 精确期望值/staging plan 形状、延期类抛错）。
全套 hisparse CPU 测试：**179 passed**，nmz16 容器实测 2026-11-24 14:22，未占卡。


## 19. P2 第二批：coordinator 状态机切片（2026-11-24 14:35）

`coordinator_state.py` 移植上游 `coordinator.py`（1154 行）中**纯记账**部分：

| 上游符号 | 本包 | 说明 |
|---|---|---|
| `_PendingPublication` / `_HiSparseRequestState` / `_PendingSpill` | ✅ 同名 dataclass | 字段与注释保持上游语义（valid/ready_prefix/pending/pinned_clean/unpinned/synced/stale 等） |
| `size_import` / `record_pending_host_import` | ✅ `ImportReservationTracker` | **'被拒 admission 留下的 size 会被丢弃'** 语义逐行保留；record 会清除 resident 标记 |
| `reserved_import_pages` / `update_import_reservation` / `_set_import_reservation` | ✅ | 多请求 reservation 求和、按已持有页释放、完成后清理 |
| `finish_host_import` / `complete_host_import` 的记账半边 | ✅ `finish_host_import` + `complete_host_import_bookkeeping` | 成功回调 complete、失败跳过；`restore=False` 时 `copies_recorded_blocks` 提升；无 resident manager 时直接返回 |
| `_promote_imported_pages` 的预算项 | ✅ `promotion_budget` | `max(free_blocks - watermark, 0) // num_resident_managers` |
| 其余（BlockPool/KVCacheBlock 分配、page transfer 规划、publish、free、spill 状态机） | ⬜ `HiSparseCoordinator` 构造即抛 NotImplementedError（P2 指针） | 需要 wheel BlockPool/managers 与数据面 |

测试：`test_hisparse_coordinator_state.py` **21 tests**（dataclass 默认值、promotion 预算与非法 manager 数、
size 消费/被拒丢弃、reservation 求和与跨请求、无 import 更新 noop、成功/失败 finish 回调、complete 记账
（restore 有无、无 manager 跳过、block_size 校验）、coordinator 延期指针）。
全套 hisparse CPU 测试：**200 passed**，nmz16 容器实测 2026-11-24 14:36，未占卡。


## 21. P3 第一批：connector 元数据/调度器壳（2026-11-24 14:50）

`connector_meta.py` 移植上游 connector.py（423L）中**纯数据与记账**部分：

| 上游符号 | 本包 | 说明 |
|---|---|---|
| `HiSparseConnectorMetadata` | ✅ 同名 dataclass + `empty()`/`has_work()` | command/host_block_copies/source_block_ids/row_mirrors/all_context_pages_resident/residency_updates |
| `HiSparseConnectorWorkerMetadata.aggregate` | ✅ | transfer 计数逐项相加、completed host-copy dst ids 取**并集**（"每个 worker 跑同样的拷贝"语义）；拒绝异类 aggregate |
| `HiSparseConnectorScheduler`（95-125） | ✅ 壳 | async_speculative / draft_kv_lookahead / import_step_tokens 字段与校验、coordinator **只绑定一次**、请求注册表 |
| `get_kv_connector_stats` | ⚠️ 无 coordinator 返回 None；有则抛 NotImplementedError(P3 指针) | 需 host BlockPool |
| `build_connector_meta` / `HiSparseConnector`（KVConnectorBase_V1 实现） | ⬜ NotImplementedError（P3 指针） | 需 coordinator 规划器、worker、HMA 接线 |

测试：`test_hisparse_connector_meta.py` **13 tests**（空元数据/有工作判定、aggregate 计数与并集/交换性/异类拒绝、
scheduler 字段校验/单次绑定/请求注册/无 coordinator stats/延期指针、connector 构造指针）。
全套 hisparse CPU 测试：**223 passed**，nmz16 容器实测 2026-11-24 14:51（GPU 可见的测试自动跑 GPU 路径）。


## 22. P3 参考数据面 + worker 记账切片（2026-11-24 15:05）

`worker_state.py` 移植上游 worker.py（999L）中 CPU/GPU 可测部分：

| 上游符号 | 本包 | 说明 |
|---|---|---|
| `_DMADescriptors` / `_allocate_dma_descriptors` | ✅ | host int64 描述符 + numpy 别名视图 |
| `_SlotMappingStaging` | ✅ | stream/event/slots/candidates/num_tokens/source_index |
| `_flatten_row_mirrors` | ✅ | 按 scheduler 请求顺序展开 |
| `_select_written_row_mirrors` | ✅ | 逐行对照上游：负 slot 过滤、不可映射 slot 丢弃、按 candidate/目的连续性/源连续性合并 run、多 group start |
| `take_transfer_updates` / `take_completed_host_copies` 记账 | ✅ `WorkerTransferTracker` | enqueued 立即上报、完成用 `event.query()` 轮询、host-copy dst 排空、无 query 事件不算完成 |
| `_restore_pages` 的数据面 | ✅ **HCU 参考实现** `copy_host_pages_to_resident` | 上游用地址型 DMA 描述符；HCU 暂无法做地址型 swap，改为按 kernel block 的 `copy_` 参考路径（2-D `[rows,row_bytes]` 缓存、多 group `resident_source_index`、越界/空块/宽度不一致全部报错） |
| `HiSparseConnectorWorker` 主体（DMA stream/event、cache handle、`swap_blocks_batch` 地址路径、镜像入队、失效） | ⬜ NotImplementedError（P3 指针） | 需 wheel 地址型 swap 算子与 worker 接线 |

测试：`test_hisparse_worker_state.py` **20 tests**（描述符/暂存/展开/镜像选择 8 例/记账 6 例/参考拷贝 CPU+GPU 4 例，
GPU 用例在无卡时自动 skip）。全套 hisparse 测试：**247 passed**（237 CPU + 10 GPU），nmz16 容器实测 2026-11-24 15:07。

## 23. 适配边界（截至 15:07）
- ✅ 全部 CPU 可移植面 + HCU 参考数据面已完成：types/block_pool/compat/backend/stats/hot_page/manager_shim/
  residency/kv_cache 布局原语/layout sizing/binding 决策/managers 策略/lease/runtime（含共享内存门限与 GPU 测试）/
  coordinator 状态机/connector 元数据与调度器壳/worker 记账与参考拷贝。
- ⬜ 硬边界（必须 wheel 侧能力或编译算子）：① 3 个 manager 接 wheel `Params`/block-table；
  ② 组装配 `get_hisparse_page_layer_configs`；③ coordinator 主体（BlockPool/Request/地址型 page transfer）；
  ④ connector 主体（`KVConnectorBase_V1` + worker + HMA）；⑤ worker 地址型 DMA/`swap_blocks_batch` 编译算子；
  ⑥ Triton 4 个 `_C_cache_ops`（residency/gather）；⑦ 8 卡 serving 一致性与性能对标。
- 结论：在**不修改 wheel、不重编算子**的约束下，hisparse 适配已推进到可实现的尽头；后续需要 wheel 升级
  （自带 hisparse）或在新 wheel 上打 manager/planner patch + Triton 数据面。


## 24. 插件侧轮子桥接（wheel 不动）+ 首次 E2E 起服到 KV 规划边界（2026-11-24 15:40）

按"补丁打在 vllm-hcu、wheel 代码不动"推进；参考 vLLM PR #67262（Kimi-K3.1 hybrid KDA+DSA
layout 支持，已抓取归档 `reference/pr67262.*`）。

新增/修改（插件侧）：
- `patch/platform/core_fix/patch_hisparse_wheel_bridge.py`：
  - 向 wheel `vllm.v1.kv_cache_interface` 注入缺失符号（SparseCacheRole/KVCacheGroupRole/
    HiSparsePageSpec/HiSparseHotPageSpec/KVCacheLayerConfig/KVCacheGroup，不覆盖已有）；
  - 缺 `vllm.v1.kv_cache_layout` 时注册 vendored KVCacheLayout；
  - **connector-factory 导入回调**注册 `HiSparseConnector`（env `VLLM_HCU_HISPARSE=1`、幂等）。
    直接 eager 注册会在平台补丁期重入 vLLM 模块并 latch `kv_connector_factory` 补丁，已改为导入边界回调。
- `hisparse/__init__.py` 改 **惰性导入**（避免注入时 `single_type_kv_cache_manager` 循环导入）。
- `connector_meta.HiSparseConnector` 可构造壳：动态继承 wheel `KVConnectorBase_V1`+`SupportsHMA`、
  抽象方法显式 NotImplemented 指针、`get_required_kvcache_layout` 返回 BLHNC/BLNHC、
  scheduler 角色建调度器壳、worker 角色报 P3 指针。
- `patch/platform/core_fix/patch_vllm_config.py`：DSpark P/D 的 "只允许 MooncakeConnector" 门禁
  对 `HiSparseConnector` 放行（同 env 门控）。
- 测试：`test_hisparse_wheel_bridge.py` 24 passed/1 skipped；全套 hisparse 仍全绿。

E2E 起服（nmz16，12 层，overlay worktree + PYTHONPATH）：
- 修前：`Unsupported connector type: HiSparseConnector`；
- 修后：connector 被 wheel 接受 → 通过 EngineCore/worker 初始化 → 进入
  `_initialize_kv_caches`（`get_kv_cache_configs`）；
- 由于 8 卡被他租户占用 ~27 GiB，需把调试用参数缩小：`KIMI3_GPU_MEM_UTIL`（不是
  `--gpu-memory-utilization` 字面量，start_r0 里 sed 不生效）+ `max-model-len` 降到
  4096 + `host_pool_gib=2`；
- 最新 detached 起服仍在初始化（engine startup handshake 被 cancelled / 启动超时），
  下一步延长启动窗口并定位 worker 侧阻塞点（host pool pinned 分配/初始化耗时）。

已知坑（记入下次）：
1. overlay worktree 是 git checkout，缺部署树里**未跟踪的编译产物** `vllm_hcu/*.so`（含 hcu_ops）——
   已复制；后续 overlay 必须同步 `.so`/`ops` 等未跟踪产物。
2. 启动工具 `start_r0.sh` 的 memutil sed 目标是字面量 `--gpu-memory-utilization 0.9`，
   生产 launcher 实际用 `KIMI3_GPU_MEM_UTIL` 环境变量。


## 25. hisparse 端到端跑通（控制面，nmz20，2026-11-24 16:10）

在 nmz20（`lwc-kimik31-test`，同一 /pod NFS、同一 wheel 0.28.1+das；nmz16 掉卡后迁移）：
- `PYTHONPATH=/pod/workspace/wt_hisparse_rt`（ported hisparse + bridge 补丁），`VLLM_HCU_HISPARSE=1`，
  `--kv-transfer-config {"kv_connector":"HiSparseConnector",...}`，12 层 / `max-model-len=4096` /
  `host_pool_gib=2` / `KIMI3_GPU_MEM_UTIL=0.80`；
- 启动 **Application startup complete**，`/v1/models` 与 `/v1/completions` 均 200 且返回真实生成；
- bench（16 prompts × 1k in / 32 out，concurrency 8）：**16/16 成功**，duration 4.58s，mean TTFT
  **1511.7 ms**，mean TPOT **18.54 ms**，output **111.7 tok/s**，total **3685.9 tok/s**；
- 日志 `Creating v1 connector with name: HiSparseConnector` **10 次**（2 engine core + 8 worker）。

控制面适配要点：
- wheel `KVCacheConfig` 无 hisparse 字段 → connector 自适应：host pool 由 `host_pool_gib` + block_size
  **插件侧推断**（2 GiB → 8192 blocks × 262144 B）并 WARNING；
- connector **worker 侧为 no-op 控制面壳**（`_NoopConnectorWorker` + connector 层
  start_load_kv/wait_for_layer_load/save_kv_layer/wait_for_save/finish_forward/... no-op）；
- **wheel 调度器直接调用 connector.wait_for_layer_load**（不是 worker 对象），connector 层必须实现；
  否则首请求报 `HiSparseConnector.wait_for_layer_load needs ... P3` 导致 EngineCore 退出（已修）。

剩余（数据面 P3/P4）：host tier 真实页搬运/residency/gather 接线 + 8 卡一致性；
参考实现 `worker_state.copy_host_pages_to_resident`、`runtime.HiSparseHostPool`、`lease`、`residency` 已就绪。


## 26. DecodeBench + HiSparse 组合（官方 MultiConnector，2026-11-24 16:45）

vLLM 官方支持多 connector，但**不能用 `kv_connector: [...]` 列表**；必须用 `MultiConnector`
包裹，子 connector 放在 `kv_connector_extra_config.connectors` 列表里（列表顺序即执行链顺序）：

```json
--kv-transfer-config '{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {"connectors": [
    {"kv_connector": "DecodeBenchConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"fill_mean": 0.015, "fill_std": 0.0}},
    {"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"host_pool_gib": 2}}
  ]}
}'
```

- **顺序很重要**：bench 场景必须 **DecodeBench 在前、HiSparse 在后**（先假填充长上下文 KV，再由 HiSparse 接管分层）。
- 0.28.1 wheel 的 `DecodeBenchConnector` 只认 `fill_mean`/`fill_std`（`SupportsHMA` ✓）；
  `startup_fill` 是更新版本的键，本 wheel 会忽略（不影响启动，填充仍按 bench 逻辑执行）。
- 两个子 connector 都必须 `SupportsHMA`（DecodeBenchConnector 和本插件 HiSparseConnector 都满足），
  否则 MultiConnector 的 HMA 断言失败。
- 插件侧还补了 DSpark P/D 门禁：`MultiConnector` 也放行（子 connector 由各自类校验）。

**实测（nmz20，12 层 / max-model-len=4096 / util 0.80 / host_pool_gib=2，未设任何 HISPARSE env）**：
- `Creating v1 connector with name: MultiConnector`（2 engine core + 8 worker），
  `HiSparseConnector: ... inferred plugin-side host pool 8192 blocks x 262144 B`；
- **Application startup complete**；`/v1/completions` 200 真实生成；
- bench（16 prompts × 1k in / 32 out，concurrency 8）：**16/16 成功**，duration 0.84s，
  mean TTFT **231.0 ms**，mean TPOT **5.74 ms**，output **610.8 tok/s**，total **20157.7 tok/s**。
- 对照（仅 HiSparse、无 DecodeBench 假填充）：TTFT 1511.7 ms / TPOT 18.54 ms / total 3685.9 tok/s
  —— 组合后预填充成本被 DecodeBench 假填充规避，符合 bench 预期。

注意：DecodeBench 的 KV 是随机假值，只能用于吞吐/延迟/稳定性压测，不能做精度验证。


## 27. `start_dpep_iLB_fork_dp2tp4_hisparse.sh` 跑通 + 真实 host tier（2026-11-24 17:20）

用户的 hisparse launcher（`/pod/workspace/kimi31pro/start_dpep_iLB_fork_dp2tp4_hisparse.sh`，
1618 launcher 的派生版：profiler 配置精简 + 默认 kv-transfer 改为
`MultiConnector[DecodeBenchConnector, HiSparseConnector(host_pool_gib=2)]`）已可直接跑通：

- 12 层 / `max-model-len=600000` / util 0.9 / nmz20：
  **Application startup complete**，`Creating v1 connector with name: MultiConnector`（2 core + 8 worker），
  `/v1/completions` 200；
- bench（16 prompts × 1k in / 32 out，conc 8）：**16/16**，TTFT **204.5 ms**，TPOT **5.64 ms**，
  total **22066.3 tok/s**。

**真实数据面第一步（本轮新增）**：
1. worker 侧 connector 现在**真的分配 host tier**：
   `HiSparseConnector worker: host pool allocated 2.00 GiB (pinned=True, process RSS 12.85 GiB)`
   ×8 worker（每 rank 2 GiB），此前只推断大小、不分配；
2. `runtime.allocate_pinned_host_pool` 在 compat pin 失败后增加 **torch `pin_memory=True` 回退**，
   HCU 上实测 `pinned=True`（HIP page-lock 可用）——异步 H2D/D2H 的前提成立；
3. RSS 证据：worker 进程 ~8.85 → **12.85 GiB**（+2 GiB host pool）。

**仍是 no-op 的部分（下一阶段）**：scheduler 侧 residency 规划（哪些页 spill/restore）、
`SparseKVPageTransfer`/`SparseKVResidencyUpdate` 非空 metadata、worker 真正执行页拷贝、
attention 侧 gather/block-table 替换（或移植 Triton 4 算子），以及 8 卡一致性验证。
所以现在 hisparse 已"占住" host tier，但还没有页在 host↔GPU 之间流动。


## 28. 4GB GPU KV + 8GB host tier + 真实页搬运自检（2026-11-24 18:20，nmz16）

nmz20 卡时到期后转到 nmz16（不动同机其他租户服务）。使用用户 launcher
`start_dpep_iLB_fork_dp2tp4_hisparse.sh` + 新加的两个 env（插件侧 patch_engine_args）：
- `VLLM_HCU_HISPARSE_GPU_BLOCKS=2000` → `cache_config.num_gpu_blocks_override`
- `VLLM_HCU_HISPARSE_MAX_MODEL_LEN=98304`（让单请求能装进 4GB KV）
- `KIMI3_KV_TRANSFER` = MultiConnector[DecodeBench, HiSparse(host_pool_gib=8)]
- `KIMI3_GPU_MEM_UTIL=0.60`（同机有租户，不与之争抢）

实测：
- **GPU KV cache = 2000 blocks × 2,105,088 B = 3.92 GiB**（用户要求的 ~4GB）；
- **host tier = 8.00 GiB/worker × 8 worker** 真实分配（日志 `host pool allocated 8.00 GiB`）；
- **真实页搬运自检**：`HiSparse data-plane selftest: ... 1024.0 MiB D2H 3.00 GiB/s,
  H2D 1.88 GiB/s, byte-equal=True`（把真实 KV cache 的 1 GiB 字节 D2H→H2D 再逐字节校验）；
- serve：Application startup complete，`/v1/completions` 200；
  bench 8/8，TTFT 313.3 ms，TPOT 6.52 ms，total **15054.1 tok/s**。

说明/边界：
- nmz16 上 `pinned=False`（torch pin_memory 回退未生效；nmz20 上曾 pinned=True）→ 异步拷贝前提在
  nmz16 尚未满足，需要再查 HCU 上 HIP page-lock 条件；
- 目前是"容量封顶 + 真实搬运能力 + 自检"，**还不是 serving 期间的按需页调度**：
  每步选择性 spill/restore（residency 规划 + attention gather/block-table 重写）仍是下一阶段。


## 29. 真正的 host-tier 卸载：4GB GPU KV + 8GB CPU offload + hisparse（2026-11-24 19:15，nmz16）

在 `start_dpep_iLB_fork_dp2tp4_hisparse.sh` 上实现真正的"KV 卸载到内存"：
- GPU KV 固定 **2000 blocks = 3.92 GiB**（`VLLM_HCU_HISPARSE_GPU_BLOCKS=2000` →
  `cache_config.num_gpu_blocks_override`；metrics `kv_cache_size_tokens=121588`）；
- host tier = **native CPU KV offloading 8 GiB**：wheel 0.28.1 自带 `CPUOffloadingSpec`，
  但 `_post_init_kv_transfer_config` 会用它覆盖顶层的 MultiConnector；插件改为把
  `OffloadingConnector` **直接作为 MultiConnector 的子 connector**（`cpu_bytes_to_use=8 GiB`），
  因此 scheduler/worker 都是同一个 MultiConnector<DecodeBench, HiSparse, Offloading>；
  启动日志 `Created mmap file /dev/shm/vllm_offload_*.mmap (8.59 GB)`；
- KV layout 统一为 **LBHNC**（DecodeBench/Offloading 的要求；HiSparseConnector 不解释 layout，
  原实现返回 BLHNC 导致 MultiConnector layout mismatch，已修正）；
- 请求路径已跑通：单请求 200、bench 64×1k **64/64**（TTFT 249.3 ms, TPOT 8.54 ms,
  total 32714 tok/s）。

**真实卸载证据（GPU→host 页搬运）**：
- 压测 128 prompts × 2048 tok（总 token > GPU 121588 容量）触发 eviction：
  `vllm:kv_offload_size_sum{transfer_type="GPU_to_CPU"} = 17.67 GB + 18.57 GB`（两 engine），
  bench 128/128 成功（TTFT 269.7 ms, TPOT 10.25 ms, total 77341 tok/s）；
- 同 seed 再跑一轮：GPU→CPU 累计 **32.2 GB + 33.1 GB**，128/128 成功
  （TTFT 230.1 ms, TPOT 8.63 ms, total 90885 tok/s）；
- `CPU_to_GPU` 本轮为 0（同 prompt 的 GPU 端块仍命中，未触发回读）；H2D 方向由
  hisparse 自检证据覆盖（1 GiB 真实 KV D2H 3.0 GiB/s / H2D 1.88 GiB/s byte-equal）。
- worker RSS ~32.9 GiB（含 8.59 GB offload mmap + 权重分片）。

仍属"两层组合"而非上游 hisparse 的"按 top-k 稀疏页调度"：GPU 端为轮转/前缀缓存淘汰驱动的
host 卸载，hisparse connector 目前是控制面 + 自带 host pool/自检；下一步是把 residency 规划接到
sparse top-k（每步只拉所需页），并让 GPU KV 进一步小于工作集。


## 35. Plugin residency milestone 1 — CPU control plane (2026-11-25)

This checkout's historical notes end at §29; §30–§34 were not present in the
handoff worktree. This section uses the requested milestone number.

Implemented entirely in the plugin, without modifying the wheel/deployed tree:

| File | Behavior |
|---|---|
| `residency_planner.py` | Per-request logical page table using `ResidencyTracker` and `LeaseManager`; union request-local top-k token offsets into sorted pages; strict LRU with page-id tie breaking; explicit spill/restore completion and failure rollback |
| `manager_glue.py` | Shared bounded resident/host slot ownership, lowest-free-slot reuse, and transfer pins on both tiers; resident block **0 is null**, usable resident blocks are **1..capacity**; host block 0 is usable |
| `coordinator.py` | Global LRU across scheduled and idle requests, protection of the entire selected working set, outstanding transfer counts across workers, deferred request cleanup, and host import reservations via `ImportReservationTracker` |
| `lease.py` | Explicit transfer lease permits pinning a HOST page's destination before beginning a restore; compute leases still require RESIDENT |
| `connector_meta.py` | `VLLM_HCU_HISPARSE_RESIDENCY=1` binds the plugin coordinator and enables metadata planning; default connector behavior is unchanged; explicit CPU `apply_transfers()` executes H2D/D2H reference copies using `worker_state.copy_host_pages_to_resident` and emits completion metadata |

### Protocol and safety

- Register requests with `coordinator.register_request(request_id, num_pages,
  resident_pages=...)`. The caller must initialize bytes in the allocated host
  slots for pages declared HOST, and in resident slots for seeded resident pages.
  Slot ownership is separate from `runtime.HiSparseHostPool` byte storage; the
  scheduler performs no tensor, pinned-memory, or device allocations.
- `ResidencyPlanner.plan(indices, manager.host, resident_capacity)` returns a
  `ResidencyPlan` containing transfers, a `SparseKVResidencyUpdate`, chosen spill
  candidates, needed pages, and blocked pages. Indices may be nested integer
  sequences or CPU integer tensors. Negative indices are padding; unknown pages
  and oversized working sets are rejected before planning mutates state.
- `coordinator.plan_step({request_id: indices})` protects all selected pages and
  chooses global victims by `(last_touched_step, request_id, page_id)`.
  Unlike the older tracker's dirty-first policy, this planner implements strict
  LRU. Explicit compute leases and optional active-tail protection forbid spill;
  active-tail protection defaults to zero for this sealed-page CPU protocol.
- A spill pins both physical slots and the logical page until acknowledgement.
  Its resident slot cannot be reused early. After D2H completion, another plan
  can restore into that slot; after H2D completion, another plan reports readiness.
  `metadata.blocked_pages` must be empty before executing the selected working
  set. `all_context_pages_resident` describes the whole context, not readiness
  of just the selected pages. In-flight transfers are not re-enqueued on retries.
- Call `worker.apply_transfers(host_2d, resident_2d, transfers,
  kernel_block_size=...)` explicitly on CPU tensors. Each cache is `[rows, width]`
  with equal dtype/width, and resident storage includes the null block. The
  worker preflights the batch before copying; restores call the existing copy
  helper directly and spills use it with reversed source/destination descriptors.
  Pass `build_connector_worker_meta()` back through scheduler
  `update_connector_output()` or acknowledge with `coordinator.complete_transfer`.
  Failed transfers roll back state/pins and can be retried.
- Import admission reserves unallocated host slots; unrelated allocations cannot
  consume them. Reservations shrink as slots are held and clear on successful
  import, failure, or cancellation. Imports require host-only request pages so
  imported bytes cannot coexist with a stale resident copy. Pending imports
  cannot be selected until their completion is reported.
- Request termination defers slot release until transfers and compute leases
  drain. Transfer IDs are shared across requests and remain unique after reuse.

### Connector input and remaining integration

The opt-in scheduler accepts the explicit extension
`scheduler_output.hisparse_step_topk_indices: dict[str, CPU_indices]` for requests
already registered with its coordinator. Absent this field it returns empty
metadata. Construction uses `hisparse_resident_capacity` when supplied, otherwise
`KVCacheConfig.num_blocks - 1`, and the existing inferred/configured host block
count. `num_workers` defaults to the configured tensor-parallel size; callers
using a different completion topology must supply the correct count.

This is a CPU milestone with one resident slot group. Automatic worker load/save
remains no-op. Real scheduler admission/top-k production, prefill/written-tail
handling, attention block-table/physical-index rewrite, device copy streams,
multi-group aggregation, and greedy-equivalence hardware validation are
**milestone 2+**, not claimed here. Do not enable this as a serving paging path
until the scheduler honors `blocked_pages` and the worker executes commands.
The legacy wheel-binding shell in `coordinator_state.py` remains separate; the
new control plane is `vllm_hcu.hisparse.coordinator.HiSparseCoordinator`.

### CPU validation

New test modules: `test_hisparse_residency_planner.py`,
`test_hisparse_coordinator_plugin.py`, `test_hisparse_manager_glue.py`.
Coverage includes top-k unions/padding, global capacity/LRU, leases, delayed and
failed transfers, dirty-byte round trips, import reservations/cancellation,
worker completion aggregation, connector gating, and atomic batch validation.

Existing accelerator tests now require `VLLM_HCU_TEST_HISPARSE_GPU=1`, removing
accelerator probes from CPU collection. The CPU pin-failure test mocks both
registration and pinned-allocation failure. Three existing baseline failures
were repaired in the bridge tests: missing `KVConnectorRole` imports and obsolete
layout expectations (the current MultiConnector-compatible layout is LBHNC).

Final results: **47 new CPU tests**; required full command:

```bash
cd /pod/workspace/wt_codex_hisparse
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q
```

**294 passed, 12 skipped, 3856 deselected**, with 14 existing torch JIT
DeprecationWarnings (28.79 s). Ten accelerator cases require explicit opt-in;
two other skips come from existing environment/idempotence checks. Syntax
compilation and `git diff --check` also passed. No GPU, server, launcher, or
model execution was used. Milestone 2 was not started.


## 36. Decode-step residency protocol — CPU milestone 2 (2026-11-25)

Supervisor decisions are implemented for **one sparse-MLA resident group**.
`num_resident_groups` is explicit on the coordinator and decode API; values
other than one raise instead of silently aliasing groups. Multi-group slot/copy
ownership remains a TODO. All validation below used CPU tensors and synthetic
scheduler/kernel holders; no model, launcher, server, device API, wheel source,
or deployed-tree source was used or changed.

### Decode API and index spaces

`decode_step.prepare_decode_step(coordinator, step_topk_indices, *,
written_tail_pages=None, kv_caches=None, host_cache=None, resident_cache=None,
num_resident_groups=1)` returns a `DecodeStep` with:

- `metadata`: page transfer plan, residency updates, blocked pages, pinned pages;
- `compact_caches`, `remapped_topk_indices`, `unique_rows`: per-request gather
  results when logical KV views are supplied;
- `pinned_pages`: compute leases owned by this handle, separate from transfer
  leases owned by the planner;
- `can_schedule` / `blocked`: immediate decisions. A blocked handle is returned
  without waiting; its scratch may already contain host-fetched bytes, but the
  caller must defer execution, finish it, acknowledge copies, and prepare again.

Top-k indices remain request-local token/row offsets. Written tails are logical
**page IDs** (register newly appended pages before preparation). Tail pages
outside top-k are included in capacity checks and restore planning. Resident
required pages are leased **before** selecting spill victims, so written tails
cannot be evicted by this or another plan. A ready step marks written tails
dirty and invalidates their host-valid bookkeeping; blocked steps do not claim
that decode writes happened.

`kv_caches[request_id]` is a CPU logical row address-space view, flattening all
leading dimensions. It must cover that request's registered pages. Without pool
tensors its resident rows plus the existing `HostRowSource` registry are the
source of bytes. `build_compact_cache` receives the registered source and
returns sorted compact rows plus a zero dummy row for all negative indices.
Int32 and int64 remapped indices preserve their original dtype/shape.

With both pool tensors supplied, each selected row is translated through
`(request_id, logical_page) -> physical slot`. HOST/RESTORING rows are fetched
from host slots through a temporarily registered `HostRowSource`; resident and
SPILLING rows use resident slots, whose bytes remain authoritative until D2H is
acknowledged. The old registry binding is restored, including on exceptions.
Only selected rows are fetched. The logical view can contain zero placeholders
in this mode; it does not duplicate authoritative KV storage. The pool tensors
are 2-D `[rows, width]`, of matching dtype/width. Resident storage includes the
null block at zero, so it needs `(resident_capacity + 1) * block_size` rows.

`finish_decode_step(handle, *, host_cache=None, resident_cache=None, failed=False)`
is idempotent. Every enabled handle must be finished, including blocked handles.
It releases its compute leases and returns row/host-row/invalid counts, copied
rows, spill/restore counts, released pages, and remaining transfer count.
Supplying both CPU pools applies that handle's spill/restore batch using the
milestone-1 worker reference API, then reports one worker's completion to the
coordinator. Multi-worker completion still waits for the configured count.
Omitting pools is a **planner-only finish**: transfer commands/pins remain live
until explicit worker acknowledgements. `failed=True` rolls back only that
handle's commands. Gather/copy validation failures also release compute leases
and cancel owned transfers; a request being freed waits for these leases to drain.

The coordinator's `blocked` and `blocked_pages` properties recompute the last
plan's readiness after acknowledgements. No sleep, thread block, implicit copy,
or device probe is involved. A completed handle remains non-executable; callers
prepare again for a fresh readiness result.

### Plugin submission and gather installation

With `VLLM_HCU_HISPARSE_RESIDENCY=1`, synthetic scheduler metadata can supply:

```python
SimpleNamespace(
    hisparse_step_topk_indices={"request": cpu_topk_indices},
    hisparse_written_tail_pages={"request": [written_page_id]},
)
```

`HiSparseConnectorScheduler.build_connector_meta` prepares the **planner-only**
decode step, exposes it as `scheduler.decode_step`, and returns its metadata
with `can_schedule` and `pinned_pages`. Call `scheduler.finish_decode_step()`
before preparing another synthetic decode step. The written-tail field may be
`{}` to select this protocol without tail writes. The milestone-1 top-k-only
input remains supported. Absent top-k still returns empty metadata; the default
connector path is unchanged. Automatic worker load/save remains no-op.

The plugin `flashmla_sparse` installation seam and import-boundary adapter now
recognize the residency flag as well as the older gather flag. All holders use
one idempotent wrapper factory; each closes over its own original callable,
looks up the host registry, and forwards extra kernel arguments. When both flags
are off, installation is skipped and even a previously installed wrapper passes
original cache/index objects and arguments directly through. Late-imported
holders can be installed without double wrapping. The existing gather's int32
searchsorted assignment is fixed to preserve the destination dtype.

### Tests and remaining scope

`tests/runtime_patch/test_hisparse_decode_step.py`: **23 passed**. Coverage:
byte-equal registered-host fetches versus a reference gather; repeated/negative
indices and int32/int64 remapping; nontrivial resident/host slots across requests;
written-tail pinning outside top-k; capacity rejection before mutation; blocked
retry and dynamic readiness; dirty bytes surviving spill; cleanup on cancellation,
gather failure, and copy validation failure; synthetic scheduler ownership;
single-group rejection; wrapper/adapter/backend installation seams using fake
kernel modules; and exact flag-off passthrough.

Required full validation:

```bash
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q
```

**317 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT deprecation
warnings (28.76 s). The 12 skips are unchanged from milestone 1. Syntax compilation
and `git diff --check` also pass.

Remaining TODOs: prefill staging is untouched; real engine submission/admission
and lifecycle callbacks, batched global block-table/index conversion, device
streams and transfer completion, multi-group support, and later GPU greedy
output equivalence. This milestone proves CPU row equivalence and protocol
behavior, not automatic serving paging or GPU numerical equivalence.


## 37. CPU residency path completion — milestone 3 (2026-11-25)

### Batched index conversion

`index_convert.logical_to_global_indices(topk_indices, req_id_per_token,
block_table, *, block_size, block_stride_rows=None, seq_lens=None,
null_block_id=0)` is a pure torch CPU implementation. For each query row it
selects that request's block-table row and converts a logical token position to
`physical_block * block_stride_rows + position % block_size`. The stride defaults
to `block_size` and supports padding between physical blocks.

Inputs are CPU int32/int64 tensors: top-k `[query_rows, ..., K]`, request IDs
`[query_rows]`, and block table `[requests, pages]`. The outputs are int64 global
IDs of the same shape and int32 valid counts along the last dimension. Negative
positions, out-of-range pages/request IDs, null or negative blocks, and optional
sequence-length overruns map to `-1`. Empty batches/tables/top-k are supported.
`null_block_id=None` permits host block zero. Inputs remain unchanged.

The lifecycle submission API also accepts `batch_topk_indices`,
`req_id_per_token`, `block_table`, `request_ids`, `block_stride_rows`, and
`seq_lens`. It returns global IDs/counts in original query order while splitting
valid logical positions by request for residency preparation. Conversion is per
block table/group; compact-cache remapping remains shared across resident groups.

### Prefill staging protocol

`prefill_stage.prepare_prefill_stage(coordinator, request_ids, seq_lens, *,
host_cache=None, resident_cache=None)` reuses
`runtime.build_hisparse_prefill_staging_plan`. Runtime null block zero is kept
separate from usable host slot zero by encoding each host slot as `slot + 1`.
The returned row IDs therefore address the **encoded source space**; subtract
one block's rows for physical host addresses. Request IDs may repeat for
prefill chunks: repeated source blocks coalesce into a single staged page.

The plan has remapped block tables, source/destination rows, a host miss mask,
and resident source-row IDs. Null and padding rows are zero-filled and are never
host misses. Resident rows override potentially stale host bytes. Group caches
and resident-row maps are returned separately for each resident group, including
groups with different row widths/dtypes. Staging copies only referenced pages.
Sequence lengths can end within the final staged page; attention uses the
sequence length to exclude trailing page rows, as in the runtime helper.

HOST pages hold logical/host-slot leases; resident pages hold compute/host-slot
leases. These leases survive until `finish_prefill_stage`, preventing eviction
or request cleanup beneath the stage. Pending spill/restore pages return an
immediate blocked result with no new leases. Empty stages are supported.
Consecutive prefill accesses advance the coordinator step counter to preserve
LRU ordering. Finish is idempotent. The decode API is separate and retains its
existing behavior. Real engine prefill/attention callbacks remain TODO.

### Multi-group slot and transfer ownership

`num_resident_groups` now supports values greater than one. A scalar
`resident_capacity` applies to every group, or callers may supply one capacity
per group. `manager.resident_groups` owns independent slot pools; the legacy
`manager.resident` alias and tensor/dictionary API remain the one-group path.
Single-group capacity/free-count queries retain direct access.

Logical page state, LRU ordering, host slot IDs and leases are shared across the
groups. A page is allocated, pinned, spilled or restored **as a unit in every
group**. The minimum capacity/free count across groups bounds admission and
restore planning; a smaller group cannot be overcommitted. Registration and
resident allocation preflight every group before allocating any slot. Each
`SparseKVPageTransfer` carries one resident block ID per group, and residency
updates carry one block-ID row per group. Failure rollback frees all destinations.
This protocol intentionally keeps the same logical working set in every group.

For multiple groups, supply tuples/lists of host/resident tensors and logical
KV dictionaries in group order. `DecodeStep.group_compact_caches` contains all
groups; `compact_caches` remains its group-zero alias. Remapped indices are shared
because the selected logical rows have the same order in every group. Host and
resident tensor dtype/width must match within a group, but may differ between
groups. Each resident tensor includes its own null block.

`decode_step.apply_cpu_transfers` preflights all groups before copying any bytes,
copies each group through the existing CPU worker reference API, and acknowledges
once **after all groups complete**. Group count does not inflate worker completion
counts. Existing multi-worker counts remain supported by the coordinator; the
bound lifecycle simulator below represents exactly one CPU worker.

### Engine submission lifecycle and opt-in scheduler hook

`engine_glue.EngineResidencyGlue` is a pure state machine with explicit
`submit(EngineSubmission(...))` and `finish(...)` calls. `RequestAdmission` carries
page count and optional caller-initialized resident pages. Submitted operations:

- `admissions`: register/grow requests, preserving host-import reservations;
- per-request or batched top-k plus `written_tail_pages`: prepare decode;
- `prefill_seq_lens`: prepare a separate prefill stage;
- `preempted_requests`: release active step leases, cancel unexecuted transfers,
  then spill unleased resident pages while retaining host slots for resumption;
- `finished_requests`: release active leases, cancel unexecuted transfers and free
  both tiers, deferring cleanup if independent external leases are still held.

A step returns `can_schedule=False` while residency/preemption is pending. No
thread blocks or waits. Finish releases the owned handle and optionally applies
CPU copies when pools are bound. Without bound pools the scheduler only emits
commands, and worker acknowledgements remain explicit. Preemption waits for
external leases/acknowledgements, then becomes `preempted`; later submission can
restore the request from its retained host pages. Metadata batches include new
preemption commands, without duplicating pending commands on retry. Free removes
host ownership and request state. A live step must be finished before another
normal submission; stop events can cancel the active step safely.

`HiSparseConnectorScheduler.build_connector_meta` accepts the synthetic field
`scheduler_output.hisparse_lifecycle = EngineSubmission(...)` behind
`VLLM_HCU_HISPARSE_RESIDENCY=1`. It exposes the owner as `scheduler.engine_glue`.
The milestone-2 written-tail input now uses the same owner, preserving its
`decode_step` handle alias and `finish_decode_step` API. This avoids leaked
leases when callers switch input forms or free a live request. The old top-k-only
milestone-1 path is still accepted. Default connector behavior and gather flags
remain unchanged; with the residency flag off, lifecycle submissions perform no
work and retain the original input object. Automatic worker load/save is still
no-op. Binding actual engine callbacks, device copies and hardware validation
remain explicit TODOs rather than claims of this CPU simulator.

### CPU tests

New modules: `test_hisparse_index_convert.py`, `test_hisparse_prefill_stage.py`,
`test_hisparse_multi_group.py`, `test_hisparse_engine_glue.py`. Tests compare
conversion to a scalar reference, exercise null/negative/empty/strided inputs,
check staged shapes/row IDs/masks/coalescing and byte equality, protect source
leases and LRU order, apply 2–3 group transfers under uneven capacity, test
atomic failures and deterministic eviction, and cover admission/deferral/retry,
preemption/resume/free, planner-only scheduler submission, batched conversion
integration, and flag-off identity. The prior single-group rejection test now
checks mismatched group-count validation.

Final new-test count: **46 CPU tests**. Required acceptance command:

```bash
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q
```

**363 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT deprecation
warnings (29.39 s). The accelerator/environment skips are unchanged. Syntax
compilation and `git diff --check` pass. New implementation/test files contain
no `torch.cuda` references. No GPU, model, serve/launcher, wheel/deployed-source
edit, or push was used.


## 38. Connector engine hooks and GPU validation playbook — milestone 4 (2026-11-25)

### Existing connector API boundary

`engine_hooks.py` adds two adapters without patching the wheel or importing an
engine runner. `SchedulerEngineHooks` wraps the milestone-3 lifecycle owner;
`WorkerEngineHooks` owns typed CPU host-slot views and their gather providers.
Both are enabled only by `VLLM_HCU_HISPARSE_RESIDENCY=1`.

The connector uses callbacks already present in the installed base API:

| Callback | Plugin action |
|---|---|
| `on_new_request` | Register requests using wheel `request_id` or legacy `req_id` |
| `update_state_after_alloc` | Admit/grow logical pages, using explicit CPU page geometry or allocated/computed context |
| `build_connector_meta` | Prepare through scheduler hooks; combine standard finished/preempted ID fields with explicit plugin top-k/lifecycle inputs; return immediate `can_schedule` decision |
| `get_num_new_matched_tokens` | Return `(None, False)` for a known blocked request so admission can retry later |
| `update_connector_output` | Apply completion counts, then finish the owned step and release compute leases |
| `request_finished` / `request_finished_all_groups` | Release active handles and free logical/host slots through lifecycle ownership |
| `register_kv_caches` | Validate CPU layer row views, initialize host mirrors and register `HostRowSource` providers |
| `handle_preemptions` / `start_load_kv` | Apply explicit CPU spill/restore commands once, before source rows can be overwritten |
| `save_kv_layer` | Refresh registered CPU host rows after writes |
| `build_connector_worker_meta` | Emit completion only after all registered layers/groups copy; merge explicit reference-copy completions |
| `shutdown` | Remove owned providers and restore previous registry bindings |

The old top-k-only input and the milestone-2/3 synthetic inputs stay supported.
The scheduler shim exposes `admit`, `finish_decode_step`, `finish_request`, and
`release_preempted`; these helpers are reached through the connector callbacks,
not new wheel callback requirements. `SchedulerOutput` inputs are not mutated.
Standard `preempted_req_ids` is version-dependent (present on the installed v2
output); worker preemption remains an existing connector API boundary.

### CPU worker byte and row ownership

Registered CPU caches must be contiguous row views (leading dimensions flatten,
last dimension is row width). Registration lays out per-layer typed host views
inside the existing pool backing, respecting dtype alignment and preflighting
total bytes before replacing any old bindings. A pool-less CPU fixture can use
an exactly sized ordinary CPU allocation. Initial sources are identity mirrors
of the physical rows that fit in host slots; the registered host rows share
storage with the pool. The cache input itself is preserved.

Transfer descriptors update physical-row to host-slot mappings. When a host slot
is reused, obsolete physical-row aliases are removed before save callbacks can
overwrite the current owner. Gather uses the registered provider. Re-registration
and shutdown restore earlier providers only if the current binding is still
owned by this worker. Device/noncontiguous inputs, aliased pointers requiring a
layout descriptor, undersized pools, and invalid transfer destinations fail
explicitly. Full layer/transfer batches are preflighted before any copy.

One-group descriptors apply the same page IDs across registered layers;
otherwise registration order defines one layer per transfer group. Completion
counts represent workers, not layers. Duplicate preemption/load callbacks do
not replay a completed command, even after its completion report was drained.
CPU saves refresh the host view/provider after writes. This is a CPU layout
contract, not a verified packed-device MLA mapping.

### Runtime snapshots

`HiSparseConnector.runtime_stats()` returns scheduler counters for requests,
resident/host/spilling/restoring logical pages, outstanding/planned transfers,
lease count, blocked step count, and per-group allocated resident slots. Worker
snapshots report registered layers, host rows, copied rows and pending completion
reports. Snapshots are detached Python values and flag-off calls return `{}`.
Debug callback logs expose the same snapshots; these are not new Prometheus
metrics. Flag-off connector behavior, cache/index identity, legacy worker
no-ops and the existing self-test path are preserved.

### Later GPU session artifacts

`docs/hisparse_gpu_validation.md` specifies a readiness gate, fixed experiment
controls, two separate real-prefill greedy runs with exact output token IDs,
then a DecodeBench-only TPOT matrix. The matrix is GPU KV **4/8/12 GiB** crossed
with host pool **12/8/4 GiB**, exact **131072 input / 1024 output** tokens,
off/on pairs, three repeats and fixed concurrency. It separates correctness
from synthetic prefill timing and lists residency/lease/memory/latency evidence.

`night_hisparse_matrix2.sh` is executable and parameterized in GPU KiB/host GiB.
It writes a CSV and per-case commands, flags, logs and result JSON; enforces exact
token lengths, paired greedy token equality or TPOT ratio <=1.10; records failures
and continues the matrix; and stops only its own server process group. The runner
uses existing plugin memory flags and correct installed plugin entry-point
names. It does not add native CPU offloading or disable the max-length admission
check. `--dry-run` and `--help` do not launch/import vLLM or load a model. Repeated
`--server-arg` / `--bench-arg` parameters preserve model-specific CLI controls.

The readiness gate is intentionally explicit: current registration accepts CPU
views and rejects device tensors. Real indexer top-k submission, packed device
layout/host-slot ownership, device stream completion and engine honoring of
blocked decode steps still require later integration/validation. Admission
deferral via the existing match callback is not a replacement for a running
step's execution gate. No GPU readiness, greedy match or TPOT result is claimed
by this CPU milestone, and the runner reports such gate failures rather than
passing a no-op paging run.

### CPU verification

`test_hisparse_engine_hooks.py` adds **24 tests**: registration/source byte equality,
aligned mixed dtypes, provider ownership/re-registration, atomic failures,
connector load/save/completion, duplicate preemption callbacks, group completion,
request allocation/finish/free, standard scheduler finish/preemption fields,
blocked admission/step decisions, snapshot counts, flag-off no-ops, completion
aggregation, and subprocess dry runs for the complete matrix and greedy phases.
The dry runs invoke no server, launcher, benchmark or model.

Final acceptance command:

```bash
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q
```

**387 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT deprecation
warnings (30.46 s). The new module separately reports **24 passed** (9.46 s).
`bash -n night_hisparse_matrix2.sh`, embedded-Python `ast.parse`, Python syntax
compilation, `--help`, CPU matrix/greedy dry runs and `git diff --check` pass.
No new implementation/test/runner code contains `torch.cuda`. No GPU, actual
server/launcher/benchmark/model execution, wheel/deployed-source edit or push
occurred in this milestone.


## 39. Last CPU readiness adapters — milestone 5 (2026-11-25)

Scope is two explicit adapter modules and their tests; existing connector,
worker hooks, gather implementation, runner and wheel/deployed sources are
unchanged. The playbook readiness checklist now separates these CPU contracts
from the real device/engine validation still required.

### Packed row and host-slot adapter

`device_adapter.DeviceTensorPolicy.require_cpu` accepts real CPU tensors and
checks placement before any tensor operation. CUDA placement raises a clear
`NotImplementedError`; tests use placement doubles without a device allocation
or probe. Other non-CPU placements are also unsupported.

`PackedRowLayout.from_paged_view(view, kv_cache_dtype)` derives block count/size,
row width, dtype itemsize, row bytes, physical block stride in rows/bytes and
storage byte offset. Supported formats are `fp8_ds_mla` with packed uint8/int8
storage, and `fp16` with float16 storage. Record widths come from the view, not
an inferred model configuration. Opaque byte views preserve the complete packed
record, including fields that must not be numerically converted.

Rows must be contiguous within each page, block strides must be aligned to whole
rows and cannot overlap, the storage pointer must be dtype-aligned, and the
attention/paged views must describe the same typed starting address and stride.
`byte_pages` shares the original storage. The 2-D physical `row_cache` includes
inter-block padding in its address space without copying a strided tensor;
row-ID validation rejects accesses into padding or beyond the last page.

`HostDeviceRowMap(layout, host_capacity, host_block_ids, device_block_ids)` is a
one-to-one map for one request/group. Host slot zero is valid, device block zero
is null. It converts dense host row IDs to strided device row IDs and back;
in-range unowned rows map to -1, while invalid IDs/dtypes/bounds fail explicitly.
Inputs are copied to protect inverse mappings from caller mutation. Empty maps
and layouts work. `host_row_source(host_cache)` creates a provider with sorted
physical row IDs; `layout.compact(indices, host_source=...)` or registry lookup
feeds the existing `build_compact_cache`. CPU tests verify byte equality for
both packed-byte and fp16 host fetches, with nontrivial slot/stride mappings.

### Explicit submission and running-step deferral

`submission.TopKSubmission.build(request_ids, logical_topk_positions,
req_id_per_token, block_tables, *, block_size, block_stride_rows=None,
seq_lens=None)` snapshots CPU request/query inputs and derives per-group int64
device row IDs and int32 valid counts through the existing converter. Queries
retain their original order. Request IDs must be unique, query request indices
must be known, top-k positions must fit table/sequence bounds, and table/stride
geometry and integer dtypes are checked. Negative positions are padding; zero
block IDs represent missing resident pages. `validate()` recomputes rows/counts
and rejects tampered or inconsistent precomputed fields.

`TopKSubmitter(coordinator).submit(payload)` returns `Admitted` or typed
`Deferred(reason)`. The boundary refuses overlapping running requests, pending
transfers, unresolved requirements belonging to the same request, stale resident
block tables and disabled residency. An unrelated blocked request does not gate
another request's ready working set. Fresh physical tables are required after
restoration. Disabled submissions return `Deferred('residency_disabled')` instead
of appearing to perform successful paging.

A new blocked plan returns its metadata and releases partial compute leases;
transfer pins survive for explicit completion. Retrying the original blocked
requirement can progress through capacity eviction and restoration without
thread waits. A ready `Admitted` handle owns compute leases until
`submitter.finish(handle)`, which is idempotent and checks handle ownership.
Blocked requirements are tied to the coordinator's request instance, and stale
completion expectations are removed after cancellation/free, so readmission of
a reused request ID does not inherit old pages or pending completion state.
No actual engine forward is invoked by these adapters.

### CPU completion topology

`CompletionTopology(num_resident_groups, num_workers=1)` registers a transfer
owner and tracks unique `(request_id, group, worker)` completions. Invalid owner,
group or worker cannot advance progress; duplicate events do not count twice.
`CPUFakeCompleter` validates the topology against the coordinator and applies
its bookkeeping acknowledgement only after every group and worker completes.
Separate requests may complete out of order. Until the final acknowledgement,
page state and transfer pins remain in flight across all groups.

This fake completer copies no bytes and emulates no device streams/events.
Replacing it with true copy completion and wiring the real caller to honor
`Deferred` are hardware/integration tasks, not results of these CPU tests.

### Verification

`test_hisparse_device_adapter.py` and `test_hisparse_submission.py` add **47 CPU
tests**. Coverage includes layout derivation vs `PagedCacheView`, shared byte
storage, row padding/alignment, fp8/fp16 host fetch equality, mapping round trips,
bounds/dtype/ownership errors, empty inputs, CUDA-placement rejection via doubles,
per-group submission rows/counts, tamper detection, blocked-step enforcement,
fake completion ordering/deduplication, and cancellation/free/readmission.

Acceptance command:

```bash
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q
```

**434 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT deprecation
warnings (30.18 s). Syntax compilation, AST inspection and `git diff --check`
pass. No device allocation/probe, model, server, launcher or benchmark execution
occurred; wheel/deployed sources are untouched. Connector/default flag-off paths
are unchanged. The playbook now marks CPU coverage separately from the remaining
real layout, indexer, engine-deferral, stream/rank completion and GPU equivalence
checks. No GPU-readiness result is claimed.

## 40. Adversarial CPU protocol audit — milestone 6 (2026-11-25)

`docs/AUDIT_CPU_PROTOCOL.md` ranks five established defects and records upstream
comparisons, repaired file/line locations, regression names, verified invariants
and remaining test gaps. Fixes preserve logical selections behind null physical
blocks; roll back preemption spills after prepare/copy failure; preserve sliced
raw storage offsets; reject duplicate worker transfer IDs before copying; and
reject fractional/overflowing row geometry. No features or wheel patches added.

Fourteen new adversarial CPU tests include nonidentity group mappings, later-group
copy failure, retry after preemption copy failure, flag-off poison inputs and a
fresh-process import side-effect check. The old batch-order test was corrected:
a selected host-only page requires capacity and deferral, not apparent readiness.

Validation: `PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
→ **448 passed, 12 skipped, 3856 deselected**, 14 existing warnings (31.94 s).
`git diff --check` passed. All audit checks used CPU only. No hardware claims.

## 41. Explicit CPU integration boundaries — milestone 7 (2026-11-25)

Part A completed the interrupted M6 audit separately in `cc32a68` (448 passed,
12 skipped). Part B adds `vllm_hcu/hisparse/integration/` without wheel or deployed
source edits. Imports install no patches and flags remain off by default.

| Module | Contract implemented and CPU-tested |
|---|---|
| `engine_patch.py` | EngineIntegration extends the connector hooks with wheel-shaped SchedulerOutput parsing, complete/new versus append/resume block lists, computed-prefix admission, prepare/finish/free callbacks and typed Deferred results. `HiSparseConnector.submit_topk(EngineSubmission)` is the explicit indexer/tail input seam. Missing input, duplicate running steps, outstanding transfers and changed blocked requirements defer without thread waits. Written tails remain required across spill/restore retries. Finished requests are freed even if a different request remains blocked. |
| `attention_patch.py` | `prepare_layer` converts batched logical positions through the block table using the packed row stride, then compacts registered/explicit physical HostRowSource rows. `forward_hook` matches the plugin sparse-MLA positional/keyword ABI, keeps negative padding masked, and passes a three-dimensional KV view to a CPU fake kernel. DeviceTensorPolicy rejects device placement before operations. No automatic production forward hook is installed. |
| `manager_patch.py` | HostBlockPool owns allocator block objects using wheel get_new_blocks/free_blocks/get_num_free_blocks signatures. It maps request/page keys to actual block IDs, preserves host block zero, preflights capacity and free batches, and releases logical leases even on exceptions. It is an independent allocator binding, not an additional allocator for coordinator-owned slots. |
| `data_movement.py` | CPUTransferApplier snapshots sources/destinations, copies all groups, verifies exact bytes (including NaNs/signed zero), rolls back a copy exception and only then acknowledges request/group/worker completion. Packed fp16 padding and nonoverlapping views into shared host backing are supported. Duplicate IDs, conflicting endpoints, invalid geometry/dtype/bounds and overlapping buffers are rejected before mutation. Completion callback retries neither recopy bytes nor repeat successful group acknowledgements. |

Read the installed wheel sources, read-only: core/sched/{scheduler,output}.py,
worker/gpu/{model_runner,kv_connector}.py, distributed/kv_transfer/kv_connector/
v1/base.py, core/{block_pool,kv_cache_manager}.py, and the plugin's sparse-MLA
backend/ops call site. Test fakes implement only the consumed attributes/methods;
AST tests compare their fields/signatures to those installed sources without
importing a GPU runner. Old explicit synthetic submissions remain supported.

Two semantic corrections accompanied integration: normal request admission no
longer treats allocated uncomputed lookahead blocks as initialized host KV; the
old admission test now uses the computed prefix and a wheel-shaped blocks object.
The existing enabled gather wrapper previously exposed its trailing zero row as
a valid attention key. It now preserves negative indices at the kernel boundary,
matching the new adapter. Its low-level reference gather keeps the zero-row API.
A CPU zero-query attention regression catches the normalization error; mere
byte-equal gathered rows would not. The audit report records this extra High
finding, discovered while writing the integration tests.

`docs/GPU_BRINGUP_PLAN.md` gives a one-day sequence, commands, exact-token greedy
and 128k correctness gates, memory-accounting checks, TP/DP/EP and graph order,
performance thresholds, artifact requirements and rollback. The existing GPU
playbook links the new helpers while retaining the closed hardware gate.

Limitations remain explicit: caller-initialized KV ownership is required;
coordinator slot IDs must be bound to the authoritative engine allocator before
live use. The wheel metadata callback returns metadata and cannot suppress an
already scheduled forward. A plugin caller must obey Deferred before attention;
real indexer/tail production, forward-hook installation, device copy streams/
events, kernel ABI, graph lifetime and group/rank completion require hardware
implementation and validation. CPU adapters reject device tensors. No serving,
model load, GPU execution, deployment, benchmark or hardware result is claimed
by M7; no wheel/deployed source edits or push occurred.

Validation: **70 new integration cases** across four test modules plus the shared
wheel-shaped fake module. Full required command:
`PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
→ **518 passed, 12 skipped, 3856 deselected**, 14 existing torch JIT deprecation
warnings (37.95 s). Syntax compilation/AST checks, no forbidden device-call text
in new modules/tests, `bash -n night_hisparse_matrix2.sh` and `git diff --check`
pass. Flag-off poison-input/identity and fresh-process import checks pass.

## 42. Complete CPU integration and written device operators — milestone 8 (2026-11-25)

Read FOLLOWUP_CODEX8.md and the supplied upstream runtime/index-group/worker
contracts. Read the upstream C++ operator implementation as well; provenance and
SHA-256 are recorded in docs/HISPARSE_ARCHITECTURE.md. No device was queried or
used. [T] denotes tested CPU implementation; [D] denotes device-specific code or
an explicit device boundary, marked **UNTESTED ON DEVICE**.

Four commits separate the requested parts:

- Part A (`74a0558`): audit fixes for unrelated slab tail geometry and failed
  planner-only preemption cancellation, with regressions. Audit evidence now also
  covers the worker mirror and hot-state generation issues found during integration.
- Part B (`ee1e13c`): RuntimeState / RuntimeSnapshot, actual wheel resident-block
  adoption, group attention construction, installed gather contexts, per-layer/
  group worker copies, full snapshot/ownership validation and rollback. The
  scheduler publishes runtime tensors and the worker consumes them only when
  residency is enabled. Explicit CPU legacy fixtures remain supported.
- Part C (`2e5e8d5`): four Triton operators and torch twins, backend cache_ops
  dispatch, shared HotIndexGroup buffers, CPU event fallback and a runnable CPU
  protocol gate. Final review also rebuilds worker mirrors from actual snapshot
  ownership and tags persistent hot state with generations so same-ID readmission
  cannot reuse stale rows.
- Part D: docs/GPU_BRINGUP_PLAN.md rewritten as an ordered single-session
  verification plan; docs/HISPARSE_ARCHITECTURE.md inventories every upstream
  component replacement, lifecycle/data flow, identity/lease invariants, flags,
  and hardware/ABI limits. Existing GPU playbook links these final contracts.

[T] Runtime tensors and lifecycle

Runtime residency is int32 [resident_groups,state_rows,pages], block zero for
HOST. Batch request_state_indices and persistent state rows are separate.
Host block zero is usable; absent host slots are -1. host_row_ids use raw host
slots; export to the upstream null-zero source table explicitly biases IDs and
adds the corresponding null host page. Detached metadata snapshots are validated
before worker mutation. State generations survive snapshots and change on reuse;
HotIndexGroup.bind resets DGI/LRU on changed ownership/generation. Group leaders
resolve once and followers reuse the same compact swap plan.

Worker layer/group mappings are explicit for multiple groups. Copies and resident
mirrors use actual physical blocks/host slots from the snapshot, not identity
aliases. All layer bytes and mappings roll back on a later failure; completions
publish only after successful verification. Written-tail leases and blocked
requirements survive reclamation retries. Flag-off entry points retain the
existing no-op/argument identity and KV bytes; importing the new modules probes
no accelerator or launches a model/runner.

[T]/[D] Data-plane operators

`triton/reference.py` provides in-place resolve_residency,
invalidate_written_slots, gather_plan and gather_compact twins. Resolver semantics
include request-contiguous speculative unions, first-reference deduplication,
protection of existing hits, deterministic oldest-slot assignment, resident
shortcuts, counts, compact plans, physical block strides, and invalid padding.
Copy operators preserve row bytes, mask hits, clamp compact counts, skip negative
rows and zero positive out-of-range host sources. Invalidation respects writer
request→state indirection in every group. It accepts owned tensor stacks instead
of unsafe raw address arrays. The resolver matches all 23 arguments in the
supplied runtime call; wrapper signatures match their CPU twins.

`get_impl(name, implementation='torch')` selects CPU; auto/triton dispatch wrappers
use CPU twins for CPU inputs and written Triton code for device inputs. Explicit
Triton selection fails clearly when unavailable. Device gather has written,
synchronous selected-row torch staging when a mapped host alias is unavailable;
it stages planned rows, not the entire host pool. No performance claim is made.
Four explicit opt-in tests compare device operators with their CPU twins later;
they are skipped here without hardware probes. No Triton kernel was compiled or
executed on device in this milestone.

[D] Limits and fallback evidence

As explicitly requested, DeviceTensorPolicy still rejects device tensors at
integration/attention/cache-registration boundaries. apply_device_transfers has
an explicit rejection and a tested transactional CPU fallback; CPUCompletionEvent
and WorkerTransferTracker test event ordering without claiming IPC support.
Shared cross-process host registration remains unsupported by this wheel;
per-rank pools avoid that dependency. The device copy/stream/event boundary is
not replaced by pretending a synchronous CPU copy completed on all ranks.

The wheel build_connector_meta callback returns metadata after scheduling and has
no running-step cancellation result. Explicit Deferred decisions and CPU caller
branches are implemented; an unmodified wheel does not turn a Deferred attention
result into a scheduler retry. This ABI limit and the mandatory device policy
keep the GPU readiness gate closed. Legacy constructors/layout factories for the
absent upstream wheel ABI remain sentinels; their active plugin replacements are
listed in the architecture inventory. No missing hardware evidence is relabelled
as a CPU implementation gap or successful GPU validation.

Validation

Required full command:
`PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k hisparse -q`
→ **572 passed, 16 skipped, 3856 deselected**, 14 existing torch JIT deprecation
warnings (38.79 s). M8 adds **54 passing CPU cases** and four opt-in device cases.
The CPU dry-run (`VLLM_HCU_HISPARSE_RESIDENCY=1 python3 -m
vllm_hcu.hisparse.integration.verify`) reports CPU_PROTOCOL_PASS, two groups,
four copied rows, exact selected bytes, zero leases and four freed host slots.
Python syntax compilation, shell syntax for night_hisparse_matrix2.sh and
`git diff --check` pass. No GPU, serve/launcher/model load, wheel/deployed source
edits, deployment or push occurred during M8.
