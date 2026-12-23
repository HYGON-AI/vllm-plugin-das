# Qwen4 W8A8 DMTP 的 Mooncake 首 token 交接和前缀复用

适用范围为 vLLM 0.33 的 V2 ModelRunner、同机 Mooncake、TP1、PP1、PCP1、DCP1，目标模型含单层 Native MTP，草稿模型为带 HC 和 MTP 前缀的 DFlash2。实验使用两个 Prefill 实例和一个 Decode 实例，每个实例 DP2、EP2。所有引擎扩展都由插件安装。

## 启用与回退

| 变量 | 作用 |
| --- | --- |
| `VLLM_HCU_MOONCAKE_FIRST_TOKEN=1` | 启用插件的首 token 交接协议 |
| `VLLM_ROUTER_HCU_MOONCAKE=parallel_first_token` | 由配套 Rust Router 提前向 D 提交解析任务，收到 P 的首 token 后才允许 D 入队 |
| `DAS_MOONCAKE_JOIN_DIR` | Router 和 D 共用同一绝对路径，须归当前用户所有且权限为 0700，每个部署单独使用一个目录 |
| `DAS_DMTP_BOUNDARY=1` | P 上启用本地整页前缀边界修复，默认关闭 |

## 前缀分叉

单层 Native MTP 在位置 i 使用下一位置的 token。因此两段文本即使前 N 个 token 相同，最后一个 MTP 键也可能不同。对支持的本地整页命中，调度器用原有写时复制机制保留源页并给当前请求分配私有页，主 KV 和 QSA 压缩索引同组时只分配一次。复制完成后，插件用已保存的目标模型页末四行 HC 和当前请求偏移后的四个 token 重算末组，更新私有 KV 及压缩索引。每页保留四行 HC，当前模型约 64 KiB。共享页和哈希不变。

只允许本地、完整且对齐的命中。多模态、LoRA 和直接输入嵌入的请求跳过该前缀查找。不支持的物理布局会在初始化阶段报错。发现缺少私有页或快照时停止本次执行，以避免静默读取错误状态。检查日志中的 `DMTP repaired private boundary`，并用实际 P 端命中计数验证。保留原始测试输入和共享长度，不能用目标百分比替代实测值。
