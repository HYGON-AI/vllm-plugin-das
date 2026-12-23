# Qwen4 W8A8 + DMTP：单卡本地前缀分叉

满足下列条件时自动启用，原启动命令不需要增加环境变量。仅回退本地优化时设置 `DAS_DMTP_LOCAL_BOUNDARY=0` 并重启；移除该变量恢复自动选择。总开关 `VLLM_HCU_USE_CUSTOM_OPS=0` 优先级更高，显式设置本地开关为 1 也不能绕过。Mooncake P 端仍需独立设置 `DAS_DMTP_BOUNDARY=1`。两条路径都不修改 Core 的下一 token 哈希或调度预读长度。

适用条件：V2、无 KV connector、模型最大长度大于 65536，来源与分叉请求的提示均至少为 65536 token，单层 Native MTP + DFlash、前缀缓存、1 token 哈希预读，TP/PP/DP/PCP/DCP 均为 1。验证配置为 gfx936、E5M2、BLHNC、`--max-num-batched-tokens 8192 --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --prefix-cache-retention-interval 2176`，以及 `VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1`。不支持的 MTP 层或缓存布局可能拒绝初始化。Worker 先用 Core 的调度器视图展开聚合缓存规格，保留原设备布局。调度器与 Worker 共用布局检查：启用 KV 事件、跨组保留不同命中长度、哈希单元不兼容或未识别到 MTP 缓存组时，不安装本地复用路径，也不分配 HC 快照。

## 行为

- 先调用 Core 原始查找。对已生成输出且正常结束的纯文本来源，额外记录新预填整页的前序哈希、末个哈希单元的摘要、物理页及注册标识。索引有上限，不保存原文，也不能单独授权复用。短提示不参与额外保留、快照和探测，避免挤占普通前缀缓存。多模态、LoRA、输入嵌入、流式追加和抢占恢复不走替代查找。
- 当且仅当下一 token 不同且整页文本一致，使用来源请求的末个哈希构造临时探测列表。要求所有缓存组能共同恢复至该页、来源页面仍为同一次注册、命中长于原结果。不更改请求哈希，不在块池中注册别名。同一哈希有多份物理页时，优先验证 Core 返回页是否有同次注册的 HC 快照；否则只允许使用仍在块池中注册且有快照的来源副本。未找到时保留原命中，包括部分页和共享边界信息。
- 只为替代命中的 MTP 主缓存和压缩索引分配私有尾页；同组只复制一次。调度器单独标记修复位置，不从复制清单推断是否需要修复。超过 64 对时，所有分批复制成功后才用调度器原始清单登记一次修复；有写冲突时保留 Core 的整体复制语义。Worker 在 Native MTP 之前利用页末四行 HC 和当前后继重算末组。共享页不被改写。每个保留快照在本模型占 64 KiB；快照或私有页缺失会报错，不能跳过修复继续推理。
- 保持原有解码选择器和投机参数不变。预填完成并生成输出后，在请求释放时按分叉自己的完整哈希登记已修复的私有页，避免同一分叉重放时在该页中断。只允许正常结束的请求登记。首次抢占释放时请求仍是 RUNNING，即使抢占计数为 0 且已经生成过 token，也不登记。中止、无输出、抢占恢复或复制仍持有引用时也不登记。修复页不当作新的 HC 来源。
- 当保留间隔等于物理页长且启用 HCU 内部检查点时，在非末段整页分块中，将原本会丢弃的内部快照对齐至前一页。通过已有的显式槽位协议把物理块及准确偏移交给 Worker，不额外切分预填。保留末段、部分页和指定共享分叉点的原有逻辑。

## 验证

启动日志检查 `DMTP local boundary enabled`、`DMTP page-aligned checkpoint`，分叉后查看 `DMTP repaired private boundary`。对 131072 token 输入，分别检查共享 121856、121857、124031、124032、124033 的 `prefix_cache_hits_total` 增量，并对照清缓存冷算、原生后继相同的热算、同一分叉重复、原来源重放。不能仅凭命中数或首 token 判断输出等价。默认性能路径并非固定数值路径。还需对照真实流量 P95 TPOT、投机接受率和并发重放；本配置下 131072 token 整体重放期望命中 131008。

在适配的 vLLM 0.33 环境运行：

```bash
HCU_ADAPTER_HOST=none _HCU_ADAPTER_ACTIVE_HOST=none PYTHONPATH=adapter_extension/src \
  python -m pytest -q tests/vllm033/test_qwen4_{local_boundary,boundary,dmtp_lookahead,dmtp_ops}.py \
    tests/vllm033/test_mamba_checkpoint_cache.py tests/vllm033/test_qwen4_qsa.py
```
