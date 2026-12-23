# Qwen4 W8A8 + DMTP：单卡本地前缀分叉

在启动 V2 服务前设置 `DAS_DMTP_LOCAL_BOUNDARY=1`，重启生效。默认关闭；回退时移除变量并重启。此开关独立于 Mooncake P 端的 `DAS_DMTP_BOUNDARY`，不需要 KV connector，不修改 Core 的下一 token 哈希或调度预读长度。

适用条件：来源与分叉请求的提示均至少为 65536 token，单层 Native MTP + DFlash、前缀缓存、1 token 哈希预读，TP/PP/DP/PCP/DCP 均为 1。验证配置为 gfx936、E5M2、BLHNC、`--max-num-batched-tokens 8192 --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --prefix-cache-retention-interval 2176`，以及 `VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1`。不支持的 MTP 层或缓存布局可能拒绝初始化。启用 KV 事件或跨组保留不同命中长度时不做替代查找。

## 行为

- 先调用 Core 原始查找。对已生成输出的纯文本来源，额外记录新预填整页的前序哈希、末个哈希单元的摘要、物理页及注册标识。索引有上限，不保存原文，也不能单独授权复用。短提示不参与额外保留、快照和探测，避免挤占普通前缀缓存。多模态、LoRA、输入嵌入、流式追加和抢占恢复不走替代查找。
- 当且仅当下一 token 不同且整页文本一致，使用来源请求的末个哈希构造临时探测列表。要求所有缓存组能共同恢复至该页、来源页面仍为同一次注册、命中长于原结果。不更改请求哈希，不在块池中注册别名。未找到时保留原命中，包括部分页和共享边界信息。
- 只为替代命中的 MTP 主缓存和压缩索引分配私有尾页；同组只复制一次。Worker 在 Native MTP 之前利用页末四行 HC 和当前后继重算末组。共享页不被改写。每个保留快照在本模型占 64 KiB；快照或私有页缺失会报错，不能跳过修复继续推理。
- 保持原有解码选择器和投机参数不变。预填完成并生成输出后，在请求释放时按分叉自己的完整哈希登记已修复的私有页，避免同一分叉重放时在该页中断。无输出、抢占或复制仍持有引用时不登记。修复页不当作新的 HC 来源。
- 当保留间隔等于物理页长且启用 HCU 内部检查点时，在非末段整页分块中，将原本会丢弃的内部快照对齐至前一页。通过已有的显式槽位协议把物理块及准确偏移交给 Worker，不额外切分预填。保留末段、部分页和指定共享分叉点的原有逻辑。

## 验证

启动日志检查 `DMTP local boundary enabled`、`DMTP page-aligned checkpoint`，分叉后查看 `DMTP repaired private boundary`。对 131072 token 输入，分别检查共享 121856、121857、124031、124032、124033 的 `prefix_cache_hits_total` 增量，并对照清缓存冷算、原生后继相同的热算、同一分叉重复、原来源重放。不能仅凭命中数或首 token 判断输出等价。默认性能路径并非固定数值路径。还需对照真实流量 P95 TPOT、投机接受率和并发重放；本配置下 131072 token 整体重放期望命中 131008。

在适配的 vLLM 0.33 环境运行：

```bash
HCU_ADAPTER_HOST=none _HCU_ADAPTER_ACTIVE_HOST=none PYTHONPATH=adapter_extension/src \
  python -m pytest -q tests/vllm033/test_qwen4_{local_boundary,boundary,dmtp_lookahead}.py \
    tests/vllm033/test_mamba_checkpoint_cache.py tests/vllm033/test_qwen4_qsa.py
```
