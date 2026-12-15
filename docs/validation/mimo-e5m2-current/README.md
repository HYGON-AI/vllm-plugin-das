适配 MiMo-V2-Flash-Channel-INT8-w8a8 在 HCU vLLM 0.33 上的 TP8＋EP8、MTP3 部署。

Plugin 保留 MiMo 专家几何准入、局部权重与 expert_map 校验，以及028 MOE_C专家映射保护。Adapter 无新增运行时代码差量。

当前命令显式指定 FLASH_ATTN 和 fp8_e5m2；MiMo Core 因 K/V head维度192/128内部选择DiffKV，不能将CLI名称当作实际kernel证据。

本轮另外依赖本地Core修复：DiffKV准入E5M2；缓存写入和读取使用torch.float8_e5m2；关闭该配置不兼容的默认Query FP8量化，Query保持BF16。Core基线3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d。这些不是Plugin实现，补丁作为审阅附件保存在docs/validation/mimo-e5m2-current/core-diffkv-e5m2.patch，尚未独立提交Core PR。

启动命令（在三仓源码及匹配native运行环境中）：

vllm serve /public/opendas/DL_DATA/llm-models/MiMo-V2-Flash-Channel-INT8-w8a8 \
  --tensor-parallel-size 8 \
  --host 127.0.0.1 --port 8202 --served-model-name default_model \
  --trust-remote-code --enable-expert-parallel --dtype bfloat16 \
  --safetensors-load-strategy prefetch \
  --attention-backend FLASH_ATTN --moe-backend aiter \
  --kv-cache-dtype fp8_e5m2 --enable-prefix-caching \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 \
  --tool-call-parser mimo --reasoning-parser qwen3 --generation-config vllm \
  --max-num-batched-tokens 16384 --max-num-seqs 64

服务run/20261208_201141确认Application startup complete。
对应HumanEval：152/164，92.68%，报告run/20261208_201141/20261208_205236。
原始报告保存在docs/validation/mimo-e5m2-current/humaneval.json。

旧TRITON_ATTN_DIFFKV配置的156/164仅作为独立历史结果，不能用于当前命令验收。选择AITER不意味着全部调用使用ASM/MOE_C。不声明性能提升、028全量迁移或最终wheel安装验收。AI辅助整理；模型验证由用户执行。
