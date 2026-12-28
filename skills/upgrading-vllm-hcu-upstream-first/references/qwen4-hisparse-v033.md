# Qwen4 W8A8 项目分支上的 HiSparse

适用于本机单卡 gfx936、V2 runner、E5M2 主 KV、2 个 KV 头、头维度 256、
压缩比 4、QSA TopK 2048，支持最多 3 个草稿 token。需要安装含有
`hisparse_resolve_residency` 和 `hisparse_gather_compact` 的 Adapter。
不启用 KV 传输、上下文并行或 Core 的 DSA HiSparse。

## 启用分层卸载

在普通 Qwen4 服务命令中保留 `--enable-prefix-caching`，使用整页复用。
去掉 `--prefix-match-unit`、`--enable-mamba-shared-prefix-checkpoint`
和自定义的前缀保留间隔。下例按 32 个请求槽、2176-token 页配置。

```bash
--additional-config '{"hcu_qwen4_hisparse":{"device_buffer_size":8256,"offload_layers":[27,31,35,39],"resident_size":4352}}'
```

* 层号从零开始，只选主模型的 `indexed_attention` 或旧名
  `qwen_sparse_attention` 层。其他层、草稿模型、
  GDN 状态和压缩索引仍使用原路径。使用与显存基线相同的 E5M2 预处理。
  当 `VLLM_HCU_QSA_FUSED_PREPARE=flash_attn` 且原生接口可用时，卸载层
  直接写入完整的主机映射，镜像层写完整设备 KV 后再发布到主机。
  禁用或缺少接口时沿用独立写入。两条路径都不得把单行设备描述符当作整页。
  重新安装后首次启动会因预处理编译因子版本变化重新编译。
  原生 MTP 从主模型的 `num_hidden_layers` 开始编号。即使草稿模型层数不同，
  也按主模型配置划分层号。草稿 KV 可独立选择 `auto` 或 `bfloat16`，
  目标层仍要求 E5M2。
  缩层后请同步更新 `offload_layers` 和 `mirror_layers` 中使用的层号。
  层号必须同时小于实际主模型层数和 `layer_types` 长度。任一层号越界，
  整组选层配置都会报错。例如缩至 36 层时，`[35, 39]` 无效。
* `device_buffer_size` 至少要容纳每轮所有选点的并集。DFlash3 需要
  4 × 2051 行，向上对齐到 64 的倍数得到 8256。每行 1024 字节。
* `resident_size` 必须同时对齐最终的管理页和 64 行热页。每层热缓存和
  预填充区合计约 394 MiB，另有页表、版本号、LRU 等开销。主机锁页内存
  按实际物理块数 × 页长 × 1024 字节 × 卸载层数预留。
* 单独配置 `device_buffer_size` 会保留完整的 GPU KV 并增加主机镜像，
  只适合功能验证。移除整个 `hcu_qwen4_hisparse` 键即可恢复原路径。
* 热缓存和驻留区按服务端 `max_num_seqs` 预分配。8 层、128 个槽位、
  每槽 8256 热行加 19584 驻留行，仅这两区就需要 27.19 GiB。
  调高显存比例不能消除初始化时的预分配。先核对模型加载和图捕获后的可用容量。
* 混合批按 CPU 元数据中的请求边界和上下文上界分段暂存。短预填充也可借用
  空闲槽位。512 行和 2048 上下文的门槛只控制 G12 选路。
* 长前缀命中后，若新查询行数 × 2051 小于上下文按完整管理页向上取整的行数，
  该请求直接用原始页表按选点读取映射的主机 KV，避免把整个前缀搬进暂存池。
  该估算只用于单请求或分段后的单个请求。未分段的多请求批次仍按暂存池容量判断，
  避免把不同请求的最大上下文和最大查询行数配对。估算按冷暂存计算，不同步读取 GPU 标签。
  例如页长 2176、已缓存 60 页、再输入 8 个 token 时，最多选取 16408 行，
  而冷暂存需复制 61 页共 132736 行。解码仍优先使用驻留缓存。

## 256K 单请求预填充

当常驻页不足以暂存单条提示时，Plugin 在 Core 核算 KV 预算前通过
WorkspaceManager 预留一个共享缓冲区。页数按 `min(max_model_len, 262144)`
向上取整到完整管理页。同一执行通道的卸载层在同一流上顺序复用这块显存，
每次读取前重新复制有效页，保留原有解码驻留表。无需新增启动参数。

以 `--max-num-seqs 7`、`resident_size=19584`、页长 2176 为例，
原池有 63 页，128K 只需 61 页。256K 需要 121 页，启动日志应出现
`Qwen4 HiSparse reserved 121 shared prefill pages`。这块缓冲区约
257.1 MiB，同一执行通道的 4 层和 8 层方案只需各预留一份。
使用相同显存比例比较启动日志的 KV 容量，检查是否减少了可用请求槽。

## 验证

1. 确认启动日志中的实际页长、`HiSparse bound`、GPU KV token 容量和图捕获。
   Eager、纯 PIECEWISE 和 FULL 模式均可在解码后再发一个预填充请求，检查
   `HiSparse decode gathered`。纯 PIECEWISE 的 FULL 图字典始终为空，
   统计从捕获完成后的首个正式批次开始。关闭图但保留 JIT 预热时，
   MRV2 也会提交非 dummy 请求。预热期间的换入不计入正式统计。
   启用休眠时，权重唤醒后原地恢复 HiSparse 索引并清空设备命中记录。
   二级休眠后仍需按 Core 流程重新加载模型权重。
   每层至多同时等待两份统计快照。诊断资源分配或提交失败会停用日志。
   仅凭锁页内存分配不能证明解码发生换入。
2. 使用同一版 wheel、相同前缀策略、并发和输入输出长度做开关对照。
   记录实际同时运行数、排队时间、抢占次数、TTFT、TPOT、接受率和输出一致性。
   容量增长不保证吞吐提升，尤其要检查主机带宽。
3. 32 × 4352 行可暂存 64 页。单条 128K 提示需要 61 页。
   整批暂存空间不足时，按 CPU 元数据确认每条长提示的边界。有短请求时
   先读短请求，再在同一流上逐条暂存和读取长提示。按每条预填充请求的
   CPU 长度上界计算暂存页数。即使同批解码上下文为 196608 token，
   16384 token 的预填充也只需 8 页。单条超过常驻池时使用共享缓冲区。
   页表过窄、无法拆分的超容量混合批、超出共享区、未预留、切换流
   或正在捕获图时，保留原有映射内存读取回退。
4. 运行 `test_qwen4_hisparse_mapping.py`、`test_qwen4_qsa.py`、
   `test_qwen4_mixed_prefill.py`、`test_qwen4_graph_dispatch.py`
   和 gfx936 上的 `test_qwen4_hisparse_hcu.py`。

## 隔离数值差异

在相同 wheel、权重、种子、请求顺序和形状下做以下对照。各轮先预热再重置前缀。
保持 KV 精度、前缀策略、DMTP3 和 Reader 参数不变。禁用融合只设置
`VLLM_HCU_QSA_FUSED_PREPARE=0`，不要关闭整个算子总控。

| 组 | Prepare | 主 KV | Reader |
| --- | --- | --- | --- |
| A | FlashAttention 融合 | GPU | 整批 |
| B | 独立 | GPU | 整批 |
| C | FlashAttention 融合 | GPU | 与 D 相同的分段 |
| D | FlashAttention 融合 | Host | 分段 |
| E | 独立 | Host | 分段 |

A/B 和 D/E 检查预处理，A/C 检查调用规模，C/D 检查映射和搬运。
C 是算子对照，生产服务没有强制 GPU 分段的开关。
`test_mixed_reader_separates_staging_from_batch_rounding` 同时调用三种
Reader，要求同分段逐位一致，另行检查整批调用的舍入误差。
端到端的 C 组需要额外的诊断插桩，不能把该单测当成整模型结果。
记录主 Q、E5M2 KV 字节、索引 Q、压缩 K、逐行排序后的 TopK 集合、
Attention 和 logits 的第一处分歧。长上下文 IFB 记录 4 层、8 层的
首个分歧 token、完全相同的请求数、投机接受率、TTFT 和 TPOT，另测
全量 164 道 HumanEval。保持输入相同，单独回放命中前缀和重用槽位的请求。

## 失效开销

每次写入更新物理槽的 64 位版本。请求再次参与解析时，检查对应热缓存，
同一请求的多个草稿行只检查一次。每层每百万物理行比旧布尔标记多约
6.68 MiB，另有每 512 个热槽 8 字节的检查时间戳和一个设备计数器。
二级休眠后清空映射和时间戳，Graph 回放地址保持不变。

在已安装对应 wheel 的空闲 gfx936 上执行
`python benchmarks/kernels/benchmark_qwen4_hisparse.py --replays 50`。
固定 32 个请求槽、8256 热行、4352 驻留行和每请求 4 个查询行，
交叉测量 1、8、32 个活跃请求与 1、4、8 层。每项取五组图回放的中位数。
单项分别测写入失效、延迟检查、驻留页表、热解析和重写行换入。
`write_and_resolve` 覆盖从记录写入到完成换入，不包含模型的 KV 投影和
Attention。分项计时使用不同命中状态，不能直接相加或外推为整模型 TPOT。
