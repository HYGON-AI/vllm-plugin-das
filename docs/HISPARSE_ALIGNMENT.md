# HiSparse 上游对齐记录

本次直接在 `feat/kimik31-hisparse` 提交。代码基线是官方 vLLM PR
[#67262](https://github.com/vllm-project/vllm/pull/67262) 最后一个 patch 的
`88fb108cbf826876a845fc8d182b3195a847743f`，并非声称该 PR 已合并。
PR 原文保存在 `docs/reference/hisparse_pr67262.patch`；逐文件来源和哈希见
`vllm_hcu/hisparse/upstream/SOURCE_MANIFEST.json`。

先读了提供的 `UPSTREAM_HISPARSE_DESIGN.md` 及
`reference/upstream_hisparse_latest/`。PR 版本还包含 KDA+DSA 混合布局、
一个 resident block 对应多个 source page、hot 实际分配前不提前 unpin、
联合峰值内存核算等修正，因此采用 PR 固定版本作为实现基准。

**GPU 未验证。** 下表的“已对齐”表示对应上游代码/生命周期已移植接线，
不表示设备精度、性能、编译或起服已验证。四个 Triton 算子和设备适配均为
**UNTESTED ON DEVICE**。本次没有设备探测、起服务、bench 或 wheel 源码修改。

## 自审更正（优先于下表原移植声明）

审计见 [CODE_AUDIT_AFTER_ALIGNMENT.md](CODE_AUDIT_AFTER_ALIGNMENT.md)。发现 C01：
MLA KV writer 仍接 host source，没有调用 resident write_target/finish_kv_update；
H06：真实 worker 的部分 DMA 失败缺少 fence/descriptor 保留协议。两项未修。
它们是已从代码和 CPU spy 证实的软件缺口，不能只归入“GPU 未验证”。
七项局部缺陷已修，但不能称生产数据流已完整对齐。原 818 个绿测没有覆盖这些链路。

## 组件对照

上游路径以固定 SHA 的 vLLM 仓库为根。插件路径以本仓库为根。
SGLang 路径以
`/pod/workspace/nw_night/20261124_k31_anomaly/reference/sglang_hisparse/`
为根；其归档只有五个 `.cuh`，没有 scheduler/manager Python 源码。
“无对应归档”不表示 SGLang 项目缺少该组件。

| 组件 | 官方 vLLM file:line | 插件 file:line | SGLang 参考 file:line | 状态 |
|---|---|---|---|---|
| resolve_residency：投机步骤 union、去重、hit 保护、LRU、物理行 | `vllm/v1/hisparse/runtime.py:929` 调用 cache op | `vllm_hcu/hisparse/triton/reference.py:75`、`vllm_hcu/hisparse/triton/kernels.py:66`、`vllm_hcu/hisparse/ops.py:53`（均位于 hisparse 下） | `hisparse.cuh:335`、`:485`、`:673`；`hisparse_spec.cuh:414` | 近似：参考语义已测；Triton 为确定性实现，未移植 CUDA warp/hash 优化 |
| invalidate_written_slots：writer→state 行映射 | `vllm/v1/hisparse/runtime.py:1075` | `vllm_hcu/hisparse/triton/reference.py:58`、`vllm_hcu/hisparse/triton/kernels.py:38`、`vllm_hcu/hisparse/ops.py:84` | `staged_write_back.cuh:65` 是写回参考；没有同 ABI 的 invalidator | 局部 tag 语义一致；fallback 使用受所有权保护的 tensor table；写尾闭环受 C01 阻断 |
| gather_plan / gather_compact：仅复制 miss、字节保持 | `vllm/v1/hisparse/runtime.py:960` | `vllm_hcu/hisparse/triton/reference.py:44`、`:49`；`vllm_hcu/hisparse/triton/kernels.py:25` | `hisparse.cuh:178`、`:888`；`hisparse_spec.cuh:417` | 参考复制语义已测；dtype/连续性支持域不同，见审计 M02/M04；设备未验证 |
| 三个实际 manager / host prefix cache / resident + hot 工作集 | `vllm/v1/core/single_type_kv_cache_manager.py:2828`、`:3045`、`:3171` | `vllm_hcu/hisparse/upstream/single_type_kv_cache_manager.py:2828`、`:3045`、`:3171`；`vllm_hcu/hisparse/alignment.py:262` | 无对应归档 | 局部 allocator 策略已测；实际 writer 仍有 C01，不能称完整 wheel 生命周期已对齐 |
| allocator / KV manager / 多 group | `vllm/v1/core/kv_cache_manager.py:132`、`kv_cache_coordinator.py:85` | `vllm_hcu/hisparse/upstream/kv_manager.py:132`、`vllm_hcu/hisparse/upstream/kv_coordinator.py:85`；`vllm_hcu/hisparse/wheel_manager.py:6` | 无对应归档 | 局部策略已测；首次 consumer/metadata 缺陷 H01/H02 已修；C01 仍阻断闭环 |
| scheduler residency / transfer ACK / preemption | `vllm/v1/hisparse/coordinator.py:92`、`:1047` | `vllm_hcu/hisparse/upstream/coordinator.py:92`、`:1047` | `staged_write_back.cuh:271` 仅搬运侧参考 | 局部协议已测：全部 ACK 后才 clean，hot 分配后复用；真实 KV 内容受 C01 限制 |
| host-resident group 规划和 max_model_len 准入 | `vllm/v1/hisparse/layout.py:80`、`:449`；`vllm/v1/core/kv_cache_planning.py:1338` | `vllm_hcu/hisparse/upstream/layout.py:80`、`:449`；`vllm_hcu/hisparse/upstream/kv_cache_planning.py:1338`；`vllm_hcu/hisparse/alignment.py:203` | 无对应归档 | 已对齐：host/device 独立预算；联合 resident/hot 峰值；保留 null 和 COW 预算 |
| 真实服务 factory / worker streams、events、地址型 DMA | `vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py:194`、`:426`、`:972` | `vllm_hcu/hisparse/executor.py:44`、`:70`；`upstream/conn_worker.py:194`、`:426`、`:972`；`upstream/backend.py:57` | `hicache.cuh:181`、`staged_write_back.cuh:271` | 正常 worker 路径有 stream/event；异常协议 H06 未修，helper 测试不证明其清理。factory 绑定上游 coordinator，传输由真实 worker 执行 |
| cache views / block tables / runtime binding | `vllm/v1/hisparse/binding.py:55`、`:227` | `vllm_hcu/hisparse/upstream/binding.py:54`、`:226`；`vllm_hcu/hisparse/alignment.py:346` | `relayout.cuh:20`、`:106` 仅布局搬运参考 | 部分接线：views/tables 有绑定，但 resident writer 缺失 C01 |
| physical top-k / index group / late top-k | `vllm/v1/attention/backends/mla/index_group.py:165`；`vllm/v1/hisparse/runtime.py:1281` | `vllm_hcu/hisparse/upstream/index_group.py:165`；`vllm_hcu/hisparse/upstream/runtime.py:1285`；`vllm_hcu/hisparse/alignment.py:512` | `hisparse.cuh:888`、`hisparse_spec.cuh:903` | Python 共享缓冲/event 协议已测，转换在该测试中为 stub；端到端受 C01 阻断；旧 gather 互斥有效 |
| Kimi DSA self-addressed cache / packed KDA+DSA | `vllm/models/kimi_k3/common/dsa_cache.py:73`、`:169`、`:210` | `vllm_hcu/hisparse/upstream/dsa_cache.py:73`、`:169`、`:210`；`vllm_hcu/hisparse/alignment.py:84`；`vllm_hcu/models/kimi_k31.py:265` | 无模型侧对应归档 | 已移植/局部测试；H02/H04 修复，整体模型仍有 C01 |
| chunked prefill、host/resident 混合预填充 | `vllm/v1/hisparse/runtime.py:458`；`index_group.py:295` | `vllm_hcu/hisparse/upstream/runtime.py:459`；`index_group.py:300`；`vllm_hcu/hisparse/upstream/scheduler_policy.py:8` | `hisparse_spec.cuh:414` 仅投机 union 参考 | 近似且未闭环：旧 FP8 upconvert 前多一次 staging，C01 未修 |
| DP/TP/EP、跨 rank 完成归并 | `connector.py:71` worker metadata aggregate；`vllm/v1/hisparse/runtime.py:246` host pool | `vllm_hcu/hisparse/upstream/conn_connector.py:71`；`vllm_hcu/hisparse/upstream/runtime.py:247` | 无 Python 协调侧对应归档 | 只有 aggregate 代码与局部测试；依赖 exactly-once 交付，多进程未验证 |

## 启用与调度约束

必须在任何 vLLM 导入前设置 `VLLM_HCU_HISPARSE_ALIGNMENT=1`，此变量已经加入
插件的 worker 环境注册表。connector extra_config 单独指定 implementation 不能
补装已经错过的 import hook，代码会明确报错。示例配置供后续验证使用，本次未执行：

```bash
export VLLM_HCU_HISPARSE_ALIGNMENT=1
unset VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK
# 在既有服务参数中使用以下 JSON；不需要修改 wheel。
KV_TRANSFER_CONFIG='{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_module_path":"vllm_hcu.hisparse.connector_meta","kv_connector_extra_config":{"implementation":"upstream","host_pool_gib":8,"reclaim_runtime_factory":"vllm_hcu.hisparse.executor:create_reclaim_runtime"}}'
```

也支持 MultiConnector 只包含一个 HiSparse 子项。混入其他 connector、重复 HiSparse
以及 PCP/DCP 大于 1 都明确拒绝，避免错误复用页所有权；DP2/TP4/EP 与 PCP/DCP
不是同一个并行维度。host_pool_gib 按 rank 分配，DP2/TP4 的总 host 内存预算应乘 8。

准入使用 host 完整历史容量与 device 工作集两份约束，不能用跳过 maxlen 检查替代。
device 仍须容纳 full indexer、KDA state、dense draft、活动 tail、hot 工作集及调度峰值。
因此“host 足够”不意味着任意长度都能在固定 device KV 预算中接纳。CPU 规划测试
用 128 KiB device budget 规划 12288 token 的混合组，其中 sparse MLA 完整历史自身
为 192 KiB；这仅证明预算路径，不是 dp2tp4 服务容量测量。

prefix hash 只在 host 数据完成后发布；transfer 的全部 rank ACK 前保留引用；hot 区
尚未实际分配时继续 pin resident。旧 wheel 的 speculative block-drop 参数转换为
上游 hash lookahead：EAGLE/EAGLE3/MTP 覆盖其依赖的后续 token，DSpark/DFlash 的
context KV 投影不加入该 lookahead。chunk stop 使用上游 reusable-prefix/checkpoint
规则。worker 的 start_step 必须在 forward 前执行，包括 wheel 标记为无 sync load
的步骤。FULL graph 使用刚构建的 metadata；无 forward 步骤仍推进传输完成事件。

## 已知差异、未做及 blocker

1. Triton resolver 保持参考语义，采用确定性顺序处理请求 union；CUDA/SGLang 的
   warp/hash 优化未移植，也没有任何带宽或时延结论。int16 slot 上限为 32768。
2. 当前优先绑定 `_C_cache_ops` / `lightop` 原生符号，否则走插件 Triton。
   invalidator 的安全 fallback 会 stack/copy 回 index tables，产生额外临时空间。
3. Host gather 使用注册 host allocation 的 device pointer，DMA 使用 native
   swap_blocks_batch 或 HIP/CUDA memcpyAsync。映射/驱动/设备编译 ABI 尚未验证；
   映射失败会报错，不会在真实路径静默同步 device 索引到 Python。
4. 旧 wheel 的 FP8 upconvert 不接收 host row 参数，先 staging 相同行再调用现有
   upconvert，增加设备临时内存和复制。这是实现差异，不能称为性能对齐。
5. 使用上游支持的每 rank 私有 host 模式；共享 host pool/IPC 事件接口有代码，
   该 backend 不启用跨进程共享 host pool。其他 connector 共存及 PCP/DCP 未支持。
6. 上游公共模块中的原有 TODO 保留；本次没有用 TODO 或 SynchronousReclaimRuntime
   代替服务执行；但这不等于 native writer 接线已完成，见 C01。旧实验路径保留但 alignment 模式绕开其准入/gather/CPU executor。
7. **GPU 未验证**：gfx938 Triton 编译、FP8 656B 行、真实 batch/kernel 参数、graph
   replay、allocator 压力、长上下文 greedy 一致性、DSpark、DP/EP 都没有设备结论。
   这些是验证 blocker；不能据 CPU 测试宣称已可起服或 Y>X 的容量验收通过。

## 验证

2026-11-26，最终代码 `91f2f2a`（checkpoint 为 `b72a7bd`）：

```bash
CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
VLLM_HCU_TEST_HISPARSE_GPU=0 VLLM_HCU_HISPARSE_DEVICE=0 \
PYTHONPATH=$PWD python3 -m pytest tests/runtime_patch -k "hisparse or sp_moe" -q
```

结果：**818 passed, 19 skipped, 3757 deselected**，14 个现有 torch JIT deprecation
warning。新增文件 `test_hisparse_alignment.py`：**54 项通过**。没有新增 skip，
19 个 skip 来自既有可选/设备测试。完整测试日志：`/tmp/hisparse-alignment-final-runtime.log`（32.25s）；
新增文件 + 原 reclaim 文件 + 两项 inventory 检查合计 **87 passed**，日志
`/tmp/hisparse-alignment-final-focused.log`（11.57s）。

后续验证按“算子对参考逐字节 → 小模型 greedy → prefix/preemption/chunk/speculation →
dp2tp4/EP → 固定 4 GiB KV 的 X/Y 容量判据 → graph/性能”顺序记录证据。
这是待执行验证计划，本次不执行、不请求 GPU 窗口。

## Checkpoint 后的 ABI 修正

| commit | 已修正问题与 CPU 证据 |
|---|---|
| `b4cc908` | 上游 prefill 传 `out=`，旧 HCU wrapper 无此参数；输出缓冲区适配与原返回顺序两项回归通过 |
| `744399e` | 新 dtype registry 在 wheel 中不存在；保留内置 quant-mode 映射；真实 KDA+DSA packing 和多 resident group 测试通过 |
| `67288f5` | native EngineCore 要读 spec.prefix_cacheable；由实际 manager group 提供，auxiliary hot/resident 排除；同步 capacity 日志分派 |
| `bd08585` | 旧 RESIDENCY/GATHER 开关不能再包装已转换的物理索引；lightop 四符号可独立于 Triton 使用 |
| `0169c89` | 旧 backend 固定 64 会拆掉 packed manager block；对齐模式采用 MultipleOf(64)，self-addressed indexer 保持 256-token 例子 |
| `91f2f2a` | factory 不能先以零值缓存 coordinator；先绑定真实 connector 的 import/re-prefill 参数，DSpark margin=8 回归通过 |

源码 manifest 现覆盖 42 个模块，包含原始固定 SHA/哈希、插件哈希/行数和本地适配来源。
已有五项 core callback 曾未列入旧 inventory 测试，现补全显式预期；最终两项 inventory 检查均通过。
所有修正均在当前分支即时提交，没有用 skip 隐藏失败。

## nmz22 continuation: packed dense FlashMLA writer (2026-11-26)

Round 11 failed while binding the DSpark dense draft: its packed manager pages
hold 1024 tokens, but FlashMLA accepts 64-token kernel pages. A dense writer's
manager slots cannot directly address the holes between packed layer pages.

The aligned binder now pairs the existing kernel view/block-table mapping with
an impl-level `do_kv_cache_update` adapter for dense FlashMLA. For manager slot
`b * manager_block_size + row`, the writer receives
`b * kernel_block_stride * kernel_block_size + row`. Both native MLA update
entry points call that method. Negative padding slots and `None` stay intact;
rebinding unwraps the old adapter before installing the new mapping. Cache
storage, manager block sizes and the configured GPU KV budget are unchanged.
The mapping guard still rejects a missing writer or an invalid physical stride.

CPU regression uses actual HCU backend declarations, the aligned resolver,
planner, device descriptors allocated on CPU, and the production layer binder.
It covers 256/1024-token packed managers, 64-token boundaries, manager-block
boundaries, block-table reads matching writer bytes, preservation of the other
layer in the same packed descriptor, negative slots and repeated binding.
Other manager groups deliberately overlay the shared pool and must not be
mistaken for disjoint layer storage.

Device validation and the 160000+32 request remain pending: nmz22's initial
preflight found no VLLM processes in this container, but eight external KFD
processes (`vpid=0`) each held about 90.8 GiB. Full preflight and CPU logs are in
`/pod/workspace/kimi31pro/hisparse_handoff/logs/`; the authoritative round record
is `LOOPDEBUG_STATUS.md` in that handoff directory.

Round 12 passed packed KV binding and reserved 4 GiB/rank, then warmup exposed
another provider boundary: aligned class methods kept the defining upstream
module's wheel CUDA scheduler globals even though the facade module had been
patched. The aligned implementation and prefill output-buffer adapter now
import HCU FlashMLA providers directly. CPU regression constructs real lazy HCU
schedulers through both mixed and separate decode metadata paths, without
replacing source globals or initializing a device. GPU and Y remain pending
until the next round.

The explicit missing-extension regression runs in a fresh Python process with
a meta-path finder refusing `vllm._flashmla_C`. It imports the aligned attention
utilities/common implementation, installs the real aligned classes and HCU
adapter in production order, constructs real HCU scheduler metadata, and sends
FP8 and BF16 calls to CPU spies at the HCU kernel boundary. No wheel/CUDA
scheduler globals are replaced to make this pass. The HCU provider's similarly
named `_flashmla_C_AVAILABLE` flag checks `flash_mla.flash_mla_interface` and its
HCU extension; it does not import the wheel's missing `vllm._flashmla_C`.

Round 13 reached metadata construction with the HCU provider and then exposed
the old wheel's missing `MLACommonMetadata.shardq`. The plugin common metadata
dataclass now owns this optional field with a `None` default; the regression
no longer injects it into test metadata instances. Full import audit output is
`hisparse_handoff/logs/round12_flashmla_import_audit.txt`.
