# HiSparse GPU block 回收：CPU 闭环与 wheel 接口方案

本次实现真正改变 **scheduler BlockPool 的引用和空闲队列**，复用现有
planner、host pool 和 WorkerIntegration 的 D2H/H2D 及字节校验。没有增加一套
KV 拷贝实现。改动直接位于部署树 `feat/kimik31-hisparse`，没有修改 wheel，
没有运行 GPU。**GPU 未实测（等卡）**；当前尚无可直接用于真实 executor 的 factory。

## 1. wheel 契约调研（当前安装版本）

以下路径均相对 `/usr/local/lib/python3.10/dist-packages/`，行号按本次读取的安装源文件。

| file:line | 实际契约和结论 |
|---|---|
| `vllm/v1/core/sched/scheduler.py:322` | scheduler 把 `kv_cache_manager.block_pool` 传给 connector 的 `bind_gpu_block_pool`。只有 pool，缺少逻辑页所属的 group/req table；仅存引用不足以安全逐页释放。 |
| `vllm/distributed/kv_transfer/kv_connector/v1/base.py:485` / `:511` | update_state_after_alloc 只能在分配后更新 connector 状态；build_connector_meta 明确不能修改 SchedulerOutput。二者都没有“取消已经排定的 forward”的返回协议，不能拿来伪造逐页回收 gate。 |
| `vllm/v1/core/sched/scheduler.py:2574` | `_free_request` 先调用 `_connector_finished`，把原有延迟条件与 connector 的 delay 结果 OR。False 才立即 `_free_blocks`。 |
| `vllm/v1/core/sched/scheduler.py:2603` | `_free_blocks` 要求请求已 finished，释放整请求并从 `scheduler.requests` 删除。不能用它实现运行中的逐页 spill。 |
| `vllm/v1/core/sched/scheduler.py:2616` | `_free_request_blocks` 在最后一次写已被处理时直接 free，否则 pop 其 blocks，按 step fence 放入 `deferred_frees`；`:2644` 的 drain 在 `processed_step_seq` 到达后才归还 pool。新的页回收也必须遵守此写完成边界。 |
| `vllm/v1/core/sched/scheduler.py:2852` | `_connector_finished` 在移除 out-of-window blocks 后取得 computed tokens 对应的 block IDs；SupportsHMA 走 `request_finished_all_groups`，其它路径只允许单 group。 |
| `vllm/distributed/kv_transfer/kv_connector/v1/base.py:543` | `request_finished` 返回 `(True, params)` 表示整请求正在异步保存/发送，scheduler 等待 `get_finished` 的 finished_sending/recving 后再释放；False 表示现在可释放。params 是对外传输参数，不能表示运行中的页被卸载。 |
| `vllm/v1/core/sched/scheduler.py:3008` | `_update_from_kv_xfer_finished` **先**调用 connector.update_connector_output，然后消费 finished_sending/recving 调用 `_free_blocks`。本实现利用此顺序完成 delayed finish。 |
| `vllm/v1/core/kv_cache_manager.py:360` | allocate_slots 按 computed/scheduled/lookahead tokens 计算所需页数，先检查 pool 空闲容量，再为各 group 分配；不是能够识别 HOST 页的分页器。 |
| `vllm/v1/core/kv_cache_manager.py:583` / `:713` | free 委托 coordinator 释放整个请求；get_block_ids 返回 manager 当前完整 block 列表。 |
| `vllm/v1/core/single_type_kv_cache_manager.py:106` / `:115` | 每 group 的 `req_to_blocks[rid][page]` 是权威逻辑位置；缺块用 pool.null_block，不能简单从列表删除。 |
| `vllm/v1/core/single_type_kv_cache_manager.py:204` / `:374` | 运行请求按 **列表长度** 判断需追加多少块；保留 null hole 可以保持逻辑 token 坐标，native allocator 也不会自动填它。restore 必须显式分配、填入这个位置。 |
| `vllm/v1/core/block_pool.py:190` | null_block 是预留的第 0 块，其 ref_cnt 不维护；它是 allocator 哨兵，不是 KV 内容或 kernel mask。 |
| `vllm/v1/core/block_pool.py:658` | get_new_blocks 从 free queue 取真实 block，ref_cnt 0→1；有缓存时还会删除旧 hash。 |
| `vllm/v1/core/block_pool.py:713` / `:734` | touch 可重取 ref_cnt=0 的排队块；free_blocks 减 ref_cnt，只有归零的非 null block 才回到队列。这才是真正的 GPU block 归还。 |
| `vllm/v1/core/block_pool.py:760` | evict_blocks 只删除 prefix hash；ref_cnt>0 的块不会被释放，不能替代 free_blocks。 |
| `vllm/v1/core/sched/scheduler.py:1616` / `:1658` | CachedRequestData 默认只发新增 IDs，不能传播中间位置的 null/restore 替换；需发送完整新表。 |
| `vllm/v1/worker/gpu_model_runner.py:1252` / `:1454` | V1 的 resumed_req_ids 会先移出 persistent batch，再用完整 IDs 替换 request table，随后重新加入。CPU bridge 复用这个已有表替换协议，**不**改变 scheduler 的请求状态或 computed tokens。 |
| `vllm/v1/core/sched/scheduler.py:1496` | native preemption 释放所有 blocks 并将 computed tokens 置 0；不能在保留 HOST 页的同时直接走这条路径。 |
| `vllm/v1/core/sched/scheduler.py:3040` / `:3114` | invalid_block_ids 是 KV 失败/重算通路，会把 computed tokens 回退到最长有效前缀。HOST 页不是损坏页，不能通过它标记。 |

因此本实现保留 computed tokens 和 block-list 长度，只将被卸载位置替换为
`null_block`；另以 `ReclaimedPage(host_block, gpu_blocks, released)`、planner state
和 request valid_pages 区别“已算好且 HOST 有效”和“尚未计算”。所有 group 原子处理。

### kernel 边界

`vllm/v1/attention/backends/mla/flashmla_sparse.py:690`、`:863` 会把逻辑 top-k
通过 block table 转换成全局 KV 行地址，然后交给 kernel。0 本身不是负索引：若直接
按 `block * block_size + offset` 使用它，会读第 0 页；把 block table 改成 -1 也不能
保证 native kernel 安全，可能产生负/越界地址。不能用“清零该页”作为正确性保证。

`flash_mla/flash_mla_interface.py:451` 的 sparse prefill ABI 规定无效 indices
用 -1 或 >=s_kv。插件 `hisparse/index_convert.py:10` 会把 null/负块转为 -1 并计有效数，
但这不等于所有 native decode/indexer/write kernel 都执行该转换。本实现采用更强门控：
`require_resident(rid, topk_union_plus_written_tail)` 必须在完整原始逻辑 top-k 上通过，
否则不能调用模型。不可先把 HOST hit mask 掉再检验，那会悄悄漏掉注意力项。

当前真实 GPU top-k 是 layer 内生成，故 scheduler 通用 callback 无法独自完成这个门控；
完整 device 实装仍须把同样 barrier 放到各 sparse MLA 的逻辑 top-k→物理索引边界。

## 2. 实现与顺序

`hisparse/integration/gpu_block_reclaim.py` 中 `GpuBlockReclaimer` 延迟绑定；
connector 的 `bind_gpu_block_pool` 注入唯一权威 pool，新增 `bind_gpu_block_manager`
再注入 KVCacheManager、group indices、同步 worker publisher 和 quiescent predicate。
**只有 pool 时不会回收。** 绑定前后对实际 ID 做校验，不能用 planner 的虚拟 slot 冒充 native block。

```mermaid
sequenceDiagram
    participant P as Planner / Scheduler
    participant W as Existing WorkerIntegration
    participant R as GpuBlockReclaimer
    participant B as Native BlockPool
    P->>W: SparseKVPageTransfer(restore=False), source pinned
    W->>W: D2H to owned host slot; verify all layer bytes
    W-->>P: all-worker completion, once per transfer
    P->>R: before_complete (not enqueue)
    R->>W: synchronously publish NULL tables; invalidate physical aliases
    R->>B: free_blocks(all selected groups)
    R-->>P: HOST + valid host slot; retire transfer lease
    P->>B: get_new_blocks(groups) for a HOST hit
    P->>W: SparseKVPageTransfer(restore=True), table still NULL
    W->>W: H2D + byte verification
    W-->>P: all-worker completion
    P->>R: publish new block IDs, then RESIDENT
    P->>P: compute lease + require_resident + kernel
```

- 选择、LRU、tail 和 lease 使用原 planner；本次不重新实现它们。
- coordinator 在 **成功完成实际 allocator/table 操作后**才 pop outstanding transfer，
  allocator 失败可以保留命令和完成计数重试，不重新 D2H。
- 唯一 transfer lease 才能 commit；有额外 compute/external lease 时延后。
  `SchedulerEngineHooks.finish` 在结束 step/release 后再次 drain 已完成回收。
- manager_glue 的 allocate_resident 在绑定后调用 **native get_new_blocks**，不再
  从独立虚拟 heap 选 restore ID；free_count 同时考虑 native pool 和现有逻辑预算。
- spill 在所有 rank 校验成功后清除权威表项/worker table/旧 physical HostRowSource alias，
  再 free。restore 在拷贝期间只保留 reservation，H2D ACK 前 table 一直为 NULL。
- 同一 transfer 的重复完成不再 free；worker 沿用其已有 _applied 去重。计数式
  connector ABI 要求聚合的 rank completion **exactly once**；跨消息重复投递无法仅凭
  count 区分不同 rank，可靠 transport 或带 rank-ID 的后续 ABI 是必要条件。
- free callback 在整次 free 前/后失败：用 touch 重新取得已释放引用，再恢复旧表。
  worker publisher 失败先恢复旧表；支持重发旧映射是 publisher 的契约。
  如果 allocator 内部已损坏或 rollback publisher 也失败，必须停止引擎，不能继续复用。
- restore 失败只回收本次 reservation，保留 HOST 数据和 NULL 表；请求销毁在 drained
  boundary 释放剩余 resident pages。request_finished 有 pending 工作时返回 True，
  drain 后在 update_connector_output 发布 finished_sending，供 scheduler 正常销毁。
- GPU_to_CPU_bytes / CPU_to_GPU_bytes 在现有 WorkerIntegration 全组成功之后累计，
  失败不计数；reclaimer.stats 提供 returned/restored/free blocks、host-only page 数。

## 3. 最小插件 monkeypatch 和仍需的 device 接口

`patch/platform/__init__.py` 已注册 `hisparse_capacity` 与
`hisparse_gpu_block_reclaim` 两个 exact-import callback，分别安装在
`vllm.v1.core.kv_cache_utils` 与 `vllm.v1.core.sched.scheduler`。
普通 `RESIDENCY=1` 不触发物理回收。显式设置
`VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM=1` 后，Scheduler 构造结束会读取 direct
HiSparseConnector 的 `kv_connector_extra_config.reclaim_runtime_factory`，
调用 `factory(scheduler, connector)`，并自动安装 scheduler binder 与容量准入。
factory 返回对象须提供 `group_indices`、同步 `publish(rid,page,ids)`、
`required_pages()`；缺少 factory/transport/实际 top-k 时会报错。
CPU/自有驱动也可直接安装：

```python
from vllm_hcu.patch.platform.framework_opt.patch_hisparse_gpu_block_reclaim import bind_scheduler

# scheduler 初始化已通过原 callback bind_gpu_block_pool。
# 调用发生在 scheduler 线程内，且上一步所有 worker 已完成。
bind_scheduler(scheduler, hisparse_connector,
    group_indices=selected_target_sparse_groups,
    publish=publish_worker_tables_and_invalidate_aliases_and_wait,
    required_pages=actual_topk_union_plus_written_tail)
```

具体补丁点和不变量：

1. `Scheduler.__init__` / `scheduler.py:322` 之后：在 pool callback 之外显式绑定
   manager 与 publisher。CPU bridge 拒绝 async/V2/非 eager，publisher 不由包内伪造。
2. `Scheduler._make_cached_request_data` / `:1616`：被回收/restore 的请求完整重发
   block table，复用 V1 resumed 表替换协议；不改变 computed tokens，不缩短列表。
   dirty request 标记不因构造一次 metadata 就清掉，防止丢弃 output 后表更新丢失。
3. `Scheduler.schedule`：只在 drained boundary 运行，先 drain ACK，验证显式 top-k/tail；
   无输入、未 restore、遗漏 scheduled 请求或 blocked metadata 都 fail closed。
   这是已有 transfer-only prepare/finish 驱动的消费方，**不是**修改 SchedulerOutput
   冒充取消 forward。该外部驱动必须执行 transfers、collect ACK、finish，再调用模型步骤。
4. `Scheduler._preempt_request` / `:1496`：对仍由 reclaimer 管理的请求拒绝 native
   preemption；先 spill/drain，完成应用层 detach，再选择保留 host 的恢复协议或销毁重算。
   不能先让 native free，再补 host copy。当前没有声称支持透明 preempt/resume。
5. GPU/runner V2（尚未实现/验证）：在 worker InputBatch CPU/GPU table、slot mapping、
   持久 request IDs 和跨 rank table version 上实现同步 publisher；等待 copy stream event，
   在设备 top-k 边界 restore+重映射，防止下一层/旧 graph 使用 stale physical IDs。
   不能把 V1 的 resumed 标志直接移植到 V2。首次 bringup 要 eager、同步调度。

prefix cache 当前明确禁用；只接受 ref_cnt=1、无 hash 的 target sparse MLA blocks。
拒绝混合 KDA/indexer/DSpark group；一个物理 block 若同时存 KDA 或 indexer 页，归还它
就会释放仍在用的 sibling 数据。该布局必须先在 KV grouping/planning 中拆成可独占
回收的 sparse-MLA group。scheduler merged spec 丢失 cache_dtype_str 时也拒绝，
不能仅靠层名推断安全。各 group block_size 必须相同；group 完成是所有层、所有 rank 的屏障。

`integration/reclaim_runtime.py::SynchronousReclaimRuntime` 提供 CPU 驱动，复用
`WorkerIntegration.start_load_kv/build_connector_worker_meta` 执行 transfer-only
spill/restore 重试。`bind_reclaim_tables/publish_reclaim_page` 维护 CPU 协议表并
撤销旧物理地址别名；每次 prepare 的 gate 只能消费一次。它不是实际 executor 的
InputBatch publisher，不能直接配置为服务 factory（还需要 workers 参数）。
生产 factory 必须对所有 TP rank 更新真实 CPU/GPU block table、slot mapping，
处理各层实际 top-k，并等待版本 ACK 后返回。
wheel 源文件无需落盘修改；device publisher、V2 和 layer-local gate 仍是 GPU
接入点，不应把当前 CPU 完成标成 GPU readiness PASS。

### Residency 感知容量准入

`hisparse/capacity.py` 与 `patch_hisparse_capacity.py` 在 wheel 两个高层入口
`check_enough_kv_cache_memory/get_kv_cache_configs` 的作用域内改变容量检查。
继续使用 wheel 的真实内存计算、max-length estimator 和 null-block 预留；
不修改 `available_memory`、`num_blocks` 或 `max_model_len`。启动要求：

- host 字节预算足以承载 max_model_len 的**全部逻辑页**；现有 host slot 在 resident
  页生命周期内也保留，因此不能按 GPU+host 简单相加。
- 显式 `resident_working_set_tokens` 覆盖 top-k 的全层 union、写尾页、prefill chunk；
  wheel estimator 算出的 GPU 最大长度必须覆盖这个工作集。
- 使用 direct HiSparseConnector、eager 同步 V1；禁止 prefix cache、speculation、
  PP/DCP/PCP、GPU block override 和 `SKIP_MAXLEN_CHECK`。每个 worker 独立过检查，
  DP replica 的 KV/host 容量不能互相借用。
- 当前仅接受独占、同页大小 `fp8_ds_mla`；混合 KDA/indexer/draft、无法证明 dtype
  的 merged group 会拒绝。Kimi 当前混合布局仍需拆组与 device gate，不能宣称已支持 Y。

绑定后的 `allocate_slots` 在放宽 native `full_sequence_must_fit` 前，按完整请求
长度预留 host 页容量，其他请求和 coordinator 的 host 分配同样看到这份预留。
没有计算过的 token 不会被标成有效 HOST KV；写入仍逐 chunk 分配真实 GPU 块，
原来的 free-block、reserved-block 和 watermark 检查继续生效。已经算好的历史页
仅在 D2H 校验和全 rank ACK 后转为 host-only；命中必须 H2D 完成才可 forward。
host 不足返回无法准入；分配失败会恢复该次预留，请求完成后释放预留。
host slot 的 stride 按所有参与层 packed page bytes 求和，不再沿用旧的单层估算。

固定 dp2tp4、4 GiB GPU KV 的 X/Y 验证命令和判据见
[HISPARSE_CAPACITY_ACCEPTANCE.md](HISPARSE_CAPACITY_ACCEPTANCE.md)。

## 4. 上游顺序对齐

本地参考：`/pod/workspace/nw_night/20261124_k31_anomaly/reference/upstream_hisparse/`。
`coordinator.py:764` 为每页/组建立 transfer 和 source/destination pins；`:988`
的 `_apply_enqueued_spills` 实际等待 **worker_completions >= expected** 才 free GPU
引用（不能被函数名中的 enqueued 误导）；`:1005` 随后发布 host valid/clean 状态。
上游 `runtime.py:352` 销毁 pinned state 前先同步。插件采取同样的 copy→全 rank ACK→
释放引用→发布状态顺序，额外先让 worker table 的旧 physical aliases 失效。
现有 LeaseManager 的 compute/transfer pins 和 coordinator 多 group 完成屏障保持使用。

## 5. CPU 测试与 GPU 验证剧本

`tests/runtime_patch/test_hisparse_gpu_block_reclaim.py` 用 fake native pool / manager /
scheduler、真实 CPU WorkerIntegration 和 CPU 张量，覆盖多组/多 rank byte-equal、
free 后异主复用旧块、restore 分配不同新 ID、NULL-before-restore、lease/LRU/压力、
重复完成、free 前/后异常、publisher/H2D 失败、空 batch、connector pool 注入、延迟
finish、完整表重发、computed tokens 不回退、不兼容 runner/prefix/shared/hash/group 拒绝。
CPU 验证命令：

```bash
cd /pod/vllm-plugin-das-2801-fork-31pro
CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
VLLM_HCU_TEST_HISPARSE_GPU=0 VLLM_HCU_HISPARSE_DEVICE=0 PYTHONPATH=$PWD \
python3 -m pytest tests/runtime_patch -k 'hisparse or sp_moe' -q
```

另覆盖真实 wheel allocator 的 X=4 / Y=6 小容量准入、跨请求 host 预留、
安装 callback→factory→scheduler→worker→ACK 的闭环、dirty 页再次 spill 刷新 host。
最终测试计数与提交号写入外部交接文件 `hisparse_handoff/RECLAIM_RESULT.md`。

后续 GPU 操作顺序（本次未执行）：

1. 使用能容纳权重的模型/并行配置；保持相同 DSpark/SP/DeepEP 配置做 A/B。先完成
   pure sparse group 拆分、device publisher、late-top-k gate 的代码，再允许 binder。
   `VLLM_HCU_HISPARSE_RESIDENCY=1 VLLM_HCU_HISPARSE_DEVICE=1
   VLLM_HCU_HISPARSE_GATHER=1`，host pool 8 GiB，固定 GPU KV budget，
   `--disable-prefix-caching --enforce-eager --no-async-scheduling`；按实际 wheel CLI 确认同步开关。
2. 固定 resident 预算 B 和 top-k/tail 工作集 W，先单请求单并发，8k→32k→128k 真实
   prefill+decode。写页完成并解除写 lease 后 spill，强制将空闲块分给第二请求并覆盖，
   再让第一请求命中旧页。不得只清零 GPU 行当作回收证据。
3. 每 step 记录 `BlockPool.get_num_free_blocks()`、ref_cnt/req_to_blocks、host slot、
   table version/rank ACK、resident/host/pending/leased pages、returned/restored blocks、
   GPU_to_CPU_bytes/CPU_to_GPU_bytes 和 TTFT/TPOT。每个真实 page transfer 的字节数
   为所有参与层实际 packed page bytes 之和，不能只按一个 256 KiB host slot 估算多层流量。
4. 验收：每释放一组独占物理块，pool 空闲计数准确增加；reuse 后原数据 restore
   byte-equal；0 次 stale/NULL selected kernel read、0 次负 ref_cnt/双 free/lease 回收；
   1000 次交替 miss/hit+request free 后所有借用 block 和 lease 归零；多 rank 相同版本。
   fixed W/B 下 sparse **allocated/in-use blocks** 稳态不超过预算（允许明确统计的
   transfer reservations/tail），不能随完整 context 页数线性增长。上下文增长后
   host-only pages 增长且 resident blocks 平台化，才是真卸载证据。
5. vLLM 预分配 KV slab 的 reserved bytes / rocm-smi 显存不会因 free_blocks 自动下降。
   本补丁省的是可复用 block 占用；要证明“更小显存”，还须用更小的固定 KV slab
   完成相同长上下文，并分别测量权重、KV slab、scratch/hotset 与 host 内存。
   若 indexer/KDA 仍全量驻 GPU，它们单独线性增长也不能算 sparse 回收失败或已全部卸载。
6. 性能只报告实测，不预设 TPOT 改善；用相同全特性设置、真实 prefill、ignore-eos
   记录 JSON，分别计 copy bytes 和 transfer waits，禁止以 CPU case 宣称 GPU 性能通过。

回滚：停止分配/新请求，等全部 forward/copy events 和 leases drain；将存活 HOST 页
restore 或销毁请求，清除 table indirection 后再解除 binder。最稳妥是停止服务并重启
原版本/不绑定 reclaimer 的路径；**不允许**在仍有 NULL holes 的活请求上热关闭。
