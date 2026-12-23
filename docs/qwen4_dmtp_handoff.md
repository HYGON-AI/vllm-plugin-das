# Qwen4 W8A8 DMTP 的 Mooncake 首 token 交接和前缀复用

适用范围为 vLLM 0.33 的 V2 ModelRunner、同机 Mooncake、TP1、PP1、PCP1、DCP1，目标模型含单层 Native MTP，草稿模型为带 HC 和 MTP 前缀的 DFlash2。实验使用两个 Prefill 实例和一个 Decode 实例，每个实例 DP2、EP2。所有引擎扩展都由插件安装。

## 启用与回退

| 变量 | 作用 |
| --- | --- |
| `VLLM_HCU_MOONCAKE_FIRST_TOKEN=1` | 启用插件的首 token 交接协议 |
| `VLLM_ROUTER_HCU_MOONCAKE=parallel_first_token` | 由配套 Rust Router 提前向 D 提交解析任务，收到 P 的首 token 后才允许 D 入队 |
| `DAS_MOONCAKE_JOIN_DIR` | Router 和 D 共用同一绝对路径，须归当前用户所有且权限为 0700，每个部署单独使用一个目录 |
| `DAS_DMTP_BOUNDARY=1` | P 上启用本地整页前缀边界修复，默认关闭 |
| `DAS_DMTP_SEED=1` | P 和 D 同时注册额外的 HC 数据，默认关闭，要求 BF16 且 HC 宽度为 8192 |
| `DAS_MOONCAKE_DIVERGENT_HITS=1` | 允许 D 端独立复用注意力页，默认关闭。变更后重启 D。 |

三项实验功能可独立关闭。修改 HC 开关时必须同时重启 P 和 D，避免传输布局不匹配。三项都关闭时仍可使用四种 Router 模式，保留原有的下一 token 依赖保护。不要在已有进程中热切换环境变量。使用不同的运行编号保存日志。

## 首 token 到首个候选

P 根据提示词得到首 token y1。P 维护 Native MTP KV 时已经用目标模型的 HC 和 y1 跑过一遍 MTP。插件保存该次前向的最终混合前状态，随 MTP 所在 Mooncake 传输组发送。每个物理页额外注册 16,400 字节，包括 8,192 个 BF16 值和 16 字节校验头。目前会随整组页传输，只有末页携带本次使用的状态。

Router 只处理首 token 和控制信息，校验请求和输入摘要。D 对首次续接的贪心纯文本请求检查提示长度、首 token、最后一个提示 token 及版本。仅在有预留投机验证位置时，D 计算最后的 HC 混合和语言模型头，写入第一个候选，仍由目标模型正常验证。缺少候选位置或校验不通过时保持原有验证输入。此功能不会跳过验证，也不为非贪心采样生成候选。首次使用会记录 `DMTP first draft initialized from remote HC`。此记录只代表候选已写入，不能用作接受率或提速证据。

## 前缀分叉

单层 Native MTP 在位置 i 使用下一位置的 token。因此两段文本即使前 N 个 token 相同，最后一个 MTP 键也可能不同。对支持的本地整页命中，调度器用原有写时复制机制保留源页并给当前请求分配私有页，主 KV 和 QSA 压缩索引同组时只分配一次。复制完成后，插件用已保存的目标模型页末四行 HC 和当前请求偏移后的四个 token 重算末组，更新私有 KV 及压缩索引。每页保留四行 HC，当前模型约 64 KiB。共享页和哈希不变。

只允许本地、完整且对齐的命中。多模态、LoRA 和直接输入嵌入的请求跳过该前缀查找。不支持的物理布局会在初始化阶段报错。发现缺少私有页或快照时停止本次执行，以避免静默读取错误状态。检查日志中的 `DMTP repaired private boundary`，并用实际 P 端命中计数验证。保留原始测试输入和共享长度，不能用目标百分比替代实测值。

## D 端分组命中

`DAS_MOONCAKE_DIVERGENT_HITS=1` 只在原生 Mooncake 消费端启用。日志中每个 D rank 应出现一次 `Mooncake DMTP independent hits active on consumer`。开关可以出现在同一套启动环境里，P 仍然使用本地统一查找和已有的尾页修复。插件不改变连接器的全局能力声明。

仅对首 token 已校验并写入输出历史、远端交接信息齐全的纯文本请求调用 vLLM 自带的分组查询。要求对齐的 Mamba 状态、单一 MLA 组和可在一个调度页内恢复的滑窗，各组均需能传输。保留 DMTP 后继检查和至少一个完整远端页。少于两个调度页的提示（当前小于 4,288 token）直接走原始查找。非整页命中、无首 token 交接、抢占重调度、直连 D、禁读缓存、LoRA、多模态或不适配的布局保持原有路径。没有外部命中时由调度器重新核对共同边界，接收失败遵循原有 fail 或 recompute 策略。

60K 的公共前缀为 51,456，D 端可复用 23 个 2,144-token 页。其余 5 页及 GDN、PLE、QSA 环形缓冲区和滑窗所需状态由 P 端交接。只有已完成接收、成功登记且尚未被淘汰的页可命中，不能保证全冷同时到达的首批请求都能共享。D 端本地匹配只代表可复用的注意力前缀，不能据此推断其余各组也命中或直接计算通信字节数。

关闭时移除开关或设为 0，重启 D。验证时按 rank 分开查看 prefix_cache_hits_total、external_prefix_cache_hits_total 和 num_preemptions_total，逐 token 比较不同后缀的冷、热和重放输出。

## 验证

在安装了对应插件的容器内运行以下回归测试。

```bash
PYTHONPATH="$PWD/adapter_extension/src" HCU_ADAPTER_HOST=none _HCU_ADAPTER_ACTIVE_HOST=none \
  python3 -m pytest -q tests/vllm033/test_mooncake_divergent.py tests/vllm033/test_qwen4_boundary.py \
    tests/vllm033/test_mooncake_parallel_seed.py tests/vllm033/test_mooncake_pd.py \
    tests/vllm033/test_qwen4_dmtp_lookahead.py tests/vllm033/test_qwen4_dmtp_prefix_hcu.py
```

真机验收需分别检查流式输出与基线逐 token 一致、分叉后源页可重复使用、六个 rank 均有工作、连接中断释放和正式压测无失败。单次测得的时延不能说明性能增益。比较吞吐前须配对固定 Router、并发、缓存命中率、显存预算和算子实现。
