# HiSparse 对齐代码自审

审计范围：`547d539..dd49867` 的 10 个提交，65 文件、+33409/-19 行。
发现项的位置默认指 `dd49867`，修复处另注明。审计仅用 CPU；**GPU 未验证**的结论不变。

结论：**原表将“移植了上游类”和“生产数据流已经接好”混为一谈，存在未修的 Critical。**
完整 MLA resident 写入路径尚未接通；不能把当前代码称为可起服、可回收正确性已验证。
本轮只修局部 ABI、元数据选择和完成通知等明确缺陷，没有重写 attention 写入流程或 DMA 恢复协议。

参考已核对：提供的 UPSTREAM_HISPARSE_DESIGN、upstream_hisparse_latest 的 runtime、
coordinator、layout、binding、三 manager、connector/worker、index_group、dsa_cache；
SGLang 五个 `.cuh`；仓库归档 PR patch。另读取同一固定 SHA 的
[csrc/hisparse_kernels.cu](https://github.com/vllm-project/vllm/blob/88fb108cbf826876a845fc8d182b3195a847743f/csrc/hisparse_kernels.cu)，
核对真实 native 参数、dtype 和字节寻址，避免仅以自己写的 torch twin 为标准。

## Critical

### C01：MLA writer 没有切换到 resident cache，write_target / finish_kv_update 未接线（未修）

证据：`vllm_hcu/hisparse/upstream/binding.py:405` 保留 `kv_caches[layer_name]` 为
host source；`upstream/attn_utils.py:445`、`upstream/worker_utils.py:953` 将其绑定到
layer；插件 `alignment.py:512` 的原 hook 只包装构造器和 `forward_impl`。
`upstream/runtime.py:1213` 的 `write_target()` 与 `:1222` 的 `finish_kv_update()`
在生产调用侧没有调用点。

wheel 只读证据：`vllm/model_executor/layers/attention/mla_attention.py:693` 直接绑定传入的
cache；`:765` 和 `:1359` 分别在 direct-call/custom-op 路径把该 cache 交给
`impl.do_kv_cache_update`。其继承实现 `vllm/v1/attention/backend.py:1065` 不识别 HiSparse
handle，直接调用 concat_and_cache_mla。于是传入的是 **host source 与 source slot**，
不是 allocator 拥有的 **resident view 与 resident slot**。这不是“缺 GPU 实测”才能发现的问题。

CPU 证据：用真实 `MLAAttention.bind_kv_cache`、真实继承的 `do_kv_cache_update`，
只把底层 concat kernel 换成记录参数的 spy：`writer receives host=True`、
`writer receives resident=False`，日志 `hisparse-audit-critical-proof.log`。没有调用设备 kernel。

影响：resident tail 未被正确写入；随后 spill/mirror 会从错误或未初始化的 resident 数据读，
物理 top-k 算对也不能保证 KV 正确。具体设备异常形式未验证，不能据此声称已发生设备内存破坏。

建议测试/后续修复：同时覆盖 direct-call、custom-op、profile/dummy、decode、speculative draft，
在 CPU spy 中断言实际 writer 的 cache、slot、row count、prepare 和 finish 顺序；
source 只作历史存储，resident 才是写目标。需与 per-layer mirror callback、prefill 读取语义一起修改，
属于 attention 数据流改动，本次依“只修低风险 bug”的要求保留为 blocker。

## High

### H01：兼容 group API 安装晚于 EngineCore 首次消费，且不支持空投影 group（已修）

`alignment.py:225` 原 planner dispatch 不安装 legacy group 属性，只在 KV manager 构造时安装。
但 wheel `vllm/v1/engine/core.py:137` 先初始化 KV，再在 `:340` 读取
`g.kv_cache_spec.prefix_cacheable`，Scheduler 在其后才创建。已有测试先安装属性，掩盖了冷启动问题。
另外 `legacy_spec.py:34`、`alignment.py:162` 的 `next(group.kv_cache_specs.values())`
遇到投影后空组会 StopIteration；组的 `unprojected_specs` 明明保留了权威 schema。

修复：planner 返回前安装兼容属性，spec 代表取 `group.distinct_specs[0]`。
回归 `test_planner_publishes_legacy_group_api_before_any_scheduler_exists` 删除预装属性，
走真实 planner，然后直接运行 wheel 首次消费表达式；包含空投影 auxiliary group。

### H02：Mamba manager 参数在 native metadata builder 转换时丢失（已修）

`alignment.py:175` 原 `metadata_spec` 把 num_speculative_blocks 直接写成全局 speculative token 数，
没有带上 group manager 的 num_prefill_checkpoint_blocks / prefill_checkpoint_alignment。
`upstream/worker_utils.py:331` 调用处已有实际 group，却未传给转换函数。
可造成 allocator 保留的 checkpoint/state 列数与 metadata builder 不一致。

修复：转换显式传入 group，保留 manager 的三个参数。回归通过真实
`AttentionGroup.create_metadata_builders` 捕获 native builder 的 spec，验证
2 speculative blocks、1 checkpoint、alignment=16 不会变成全局 5/0/None。

### H03：native-first resolver 的统计 dtype 与 native C++ ABI 冲突（已修）

`upstream/backend.py:19` 原使用 int64；官方 C++ `hisparse_kernels.cu:1226` 明确要求
两元素 UInt64 stats。`ops.py:67` 找到 native 符号就直接调用，因此安装 native op 时反而启动失败。
旧“native priority”测试只记录任意参数，没有检查实际 native 合约。

修复为 uint64；回归走真实 RuntimeCacheOps 分派到遵守该 C++ 约束的 CPU stub。
这证明 dtype/分派修复，不证明 native kernel 已执行。

### H04：MLA hook 重读 raw context，覆盖已经解析好的 metadata（已修）

`alignment.py:533` 原 wrapper 忽略 forward_impl 的 attn_metadata 参数，重读 forward context。
wheel direct-call 在 `mla_attention.py:744` 支持 list[dict]；wrapper 却把该 list 原样传给
HiSparse `_prepare_for_batch`，后者访问 `.num_actual_tokens` 会失败。raw context=None 时也会错清批状态。

修复：使用原 forward_impl 签名绑定得到的 attn_metadata。三种 raw context（dict/list/None）
均验证下游收到同一个已解析 metadata；不触碰 C01 的 writer 流程。

### H05：host COW 复制失败也会被通知为已完成（已修）

`upstream/conn_worker.py:543` 原先在同步/实际 copy 之前就写入 `_completed_host_copy_dst_ids`。
CPU copy 抛异常后，该完成队列仍包含 destination；若随后被收集，会错误释放 coordinator 的复制引用。

修复：成功 copy 且 shared barrier 完成后才发布完成 ID。回归注入真实 worker 方法的
CPU copy 失败，确认完成队列为空；没有把“命令已经准备好”当作数据完成。

### H06：真实 worker 的部分 DMA 失败没有完成 fence/descriptor 保留协议（未修）

`upstream/conn_worker.py:634` 在 backend swap 返回后才 record event，`:641` 才将 descriptor
放入 pending 队列、更新 `_dma_submitted`。`upstream/backend.py:74` fallback 逐项提交；
第二个 memcpy 返回错误时，第一个可能已经提交。异常将跳过所有完成记录。

CPU 注入 backend“部分提交后抛错”，真实 `_submit_dma_descriptors` 返回后 pending fence/descriptor=0、
submitted=False，见 proof 日志。worker 成员仍持有 host/resident endpoints，故不能断言立即 UAF；
但当前接口不能安全继续/重试，也不能宣称任意失败都能按事件清理。shutdown 正常路径会同步 DMA stream，
但同步本身失败也没有完整清理证明。

建议测试/修复：区分“未提交/部分提交/完整提交”，异常也保留 fence/owners，禁止对未完整的 transfer
发布完成 ACK；在 worker shutdown/fatal 路径验证排空。该协议改动留给单独修复。
本轮只修 M01 的确定性输入错误，不把它写成 H06 已解决。

## Medium

### M01：无效 DMA batch 的前半段已经被提交（已修）

`upstream/backend.py:71` 原在逐项 memcpy 的循环中逐项检查地址/size。
输入 [(src=10,dst=20,size=4),(src=0,dst=30,size=4)] 会先提交第一项才报错。
修复为整批 preflight 后才加载 runtime/取 stream/提交；CPU spy 确认提交数为 0。
真实驱动在合法输入上返回异步错误仍属于 H06。

### M02：Triton gather 对非连续 plan 的寻址不同于 torch twin（已修拒绝路径）

`triton/kernels.py:31` 使用 S+p/T+p/M+p 的平铺地址，原 `_device_gather:164` 不检查 plan stride；
torch `_copy` 使用 flatten 的逻辑元素。例如 arange(8).reshape(2,4)[:,::2]：
torch 选择 0/2/4/6，而 kernel 平铺指针读 0/1/2/3。

修复为设备分派在 launch 前明确拒绝非连续 source/dest/mask/count。回归用 CPU 张量验证
reference 的逻辑行，再以禁止 launch 的 fake 检查 device helper 的拒绝路径。
没有声称 kernel 现已支持任意 strides。hot page stride 则由 STRIDE 参数实现，不能与 plan stride 混淆。

### M03：stream/event 测试验证的是未被服务使用的 helper（声明降级）

`executor.py:12` 的 StreamEventTransport 在生产代码中没有构造调用点；factory 只绑定 coordinator，
真实 stream/event 位于 `upstream/conn_worker.py:297`、`:402`、`:619`。
旧 fake transport 测试不能证明该 worker 的异常所有权正确。已保留 helper，不在审计中删除 API，
但撤回“该测试已证明生产 factory 完整生命周期”的推论。

### M04：CPU/native/Triton 只有受限输入域可比，测试覆盖被夸大（声明降级）

torch twin 接受 int64 plans 和部分非连续 views；native C++ 对 plan 为 contiguous int32、
LRU=int16、written_slots=int64 有明确要求。Triton resolver 对连续性有检查，但不像 C++
那样完整校验 hot table 几何、输出 dtype、所有 shape；动态越界主要靠 device_assert。
不能把“auto 在 CPU 上跑过”写成 Triton/C++ 等价性测试：auto/triton 接收 CPU tensor 时仍走同一个 twin。
后续需要 metadata 合约校验与设备 differential tests。原测试对 strided hot pages、count clamping、
writer→state indirection 的 CPU 证明仍有效。

## Low

### L01：表格行号及官方/插件列混用（已修正文档）

旧 HISPARSE_ALIGNMENT 的 DP 行将官方 runtime 路径误写为插件路径，factory 行号在修复后过期。
文档新增审计优先说明与当前状态表，历史表只能作为移植清单，不能当作完整接线证据。

## 每条对齐声明的复核结果

| 原组件行 | 复核结论 |
|---|---|
| resolve_residency | C++ 算法阶段与 twin/TRITON 静态对照：union、hit 保护、miss 顺序、LRU 次序一致意图；非设备 differential 结果；H03/M04 |
| invalidate_written_slots | 与 C++ :898 逐项核对 writer→state、slot>=0 且<=INT32_MAX、每 group 清除相同 tag；不负责 lease，也不补偿 C01 |
| gather_plan / compact | 原生 :841/:871 与参考代码均按 miss mask/count 复制字节；hot stride 显式参与地址；M02 修复，dtype/输入域见 M04 |
| 三 manager | 类/工厂分派存在；真实 pools、prefix 发布和复用局部测试有效；完整 wheel 生命周期受 H01/H02/C01 阻断 |
| allocator / 多 group | 独立 host pool、共用 GPU pool、group page 参数有实际实例证据；无普遍无泄漏证明；新增 pending-preempt/reuse 测试 |
| scheduler residency / ACK / preempt | coordinator 以全部 ACK 判定 clean，旧/新 request_state 用对象身份区分；实际 host 内容正确性受 C01 限制 |
| host planner / maxlen | host/device 分预算、联合峰值和 null/COW 预算在真实 planner 中有效；H01 才补齐首次 consumer |
| factory / stream/event/DMA | factory 绑定真实 connector coordinator；正常 worker 路径有 streams/events；M03 测试不覆盖它；H06 未修 |
| views / runtime binding | host/resident/hot views 与 table 有绑定代码；**writer 未选 resident**，因此由“已对齐”降为“有 Critical 缺口” |
| physical top-k / index group | leader/follower 共用缓冲、plan、event 的 Python 协议有测试；旧 gather 互斥有效；转换 mock 不证明真实 kernel 索引值和 C01 KV 正确性 |
| dsa_cache | K31 选取 cache class、self-addressed spec/slot metadata、packed block 测试有效；H02/H04 修复后仍不能宣称整模型闭环 |
| chunked prefill | 计划/额外 staging 有代码；C01 和未测 DMA/内核使整条路径仍未验收 |
| DP/TP/EP / aggregate | worker metadata.aggregate 计数求和有实现；依赖 exactly-once 输出交付；没有多进程完成/重放证明，声明降级 |

## 已验证正确的不变量与局限

- 源码及实例证据：Source 的 host pool 与 resident/hot GPU pool 分离；source 分配不重复占用 GPU block 数。
- 现有真实 manager 用例：只收到部分 worker ACK 时不能释放 transfer 引用；hot 未实际分配前不 unpin；
  allocator reuse 通知会清除旧 residency。不是仅验证 Python 类名。
- 新增 pending-transfer 用例：preempt/free 后，旧 transfer 保留引用；相同 request_id 的新请求使用
  另一个 request_state，旧 ACK 不改变其 block IDs/valid_pages；旧/新引用全部完成并 free 后，
  host/GPU free block 数回到初始值，覆盖 resident/source block 比例 1 和 2。
- 现有 prefix 用例：未完成全部 host copy ACK 前不发布 hash；完成后 host 前缀可被另一个请求命中。
  这里的“完成”是 CPU 注入的协议事件，不是已经复制了真实模型 KV。
- CPU reference 对 strided hot page、负索引、正向越界置零、clamp(count,0,K)、原 hit 保持和
  writer state-row indirection 有值级断言。没有编译/执行 Triton/native。
- group leader 只发一次转换并复用缓冲、followers 等待 physical-ready 的调用顺序已测；
  转换函数在该测试里是 stub，不属于索引算法/真实 late-top-k 的证明。
- alignment 开启时，即使旧 RESIDENCY/GATHER=1，旧 gather wrapper 也透传，不重复 remap。
- 本轮局部修复的新反例均以 CPU doubles 先复现；没有新增 skip 来隐藏失败。

## 验证记录

新增 `tests/runtime_patch/test_hisparse_alignment_audit.py`。审计中曾出现的红测用于定位上述缺陷；
原测试把 host pool 15 个可用块误当能同时容纳两个 8-page 请求，已改成 8+4-page 的合法测试预算，
并通过真实 advance_scheduled 创建新 request_state，而不是假定 allocate_slots 已创建该状态。
不把这些测试前提错误算作生产缺陷。

最终命令与通过数见本文件末尾及交接文件。CPU-only，禁止 GPU 的限制全过程保持。

```bash
CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
VLLM_HCU_TEST_HISPARSE_GPU=0 VLLM_HCU_HISPARSE_DEVICE=0 \
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k "hisparse or sp_moe" -q
```

最终代码 `f3e60d8`：**829 passed, 19 skipped, 3757 deselected**，14 个既有 torch JIT warning，35.13s。
审计文件自身 **11 passed**（11.01s），无新增 skip。`git diff --check`、42 个 manifest
哈希及改动 Python AST 校验通过。日志已归档至 `hisparse_handoff/audit-*`。

本轮代码提交：`41e3a34`（首次消费/metadata/dtype）、`86a6b3f`（空投影组、resolved metadata、
失败 copy ACK、DMA preflight）、`f3e60d8`（gather plan 连续性与审计结论）。
没有修改 wheel、创建分支/worktree、push、起服务或访问 GPU。Critical C01 / High H06 保留为软件 blocker。
