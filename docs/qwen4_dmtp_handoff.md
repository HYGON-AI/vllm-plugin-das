# Qwen4 W8A8 DMTP 的 Mooncake 首 token 交接和前缀复用

适用范围为 vLLM 0.33 的 V2 ModelRunner、同机 Mooncake、TP1、PP1、PCP1、DCP1，目标模型含单层 Native MTP，草稿模型为带 HC 和 MTP 前缀的 DFlash2。实验使用两个 Prefill 实例和一个 Decode 实例，每个实例 DP2、EP2。所有引擎扩展都由插件安装。

## 启用与回退

| 变量 | 作用 |
| --- | --- |
| `VLLM_HCU_MOONCAKE_FIRST_TOKEN=1` | 启用插件的首 token 交接协议 |
| `VLLM_ROUTER_HCU_MOONCAKE=parallel_first_token` | 由配套 Rust Router 提前向 D 提交解析任务，收到 P 的首 token 后才允许 D 入队 |
| `DAS_MOONCAKE_JOIN_DIR` | Router 和 D 共用同一绝对路径，须归当前用户所有且权限为 0700，每个部署单独使用一个目录 |
