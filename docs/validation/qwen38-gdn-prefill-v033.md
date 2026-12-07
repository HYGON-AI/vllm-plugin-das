# feat(qwen38): add optional AITER GDN H prefill provider

> 独立 MR 基线为官方 `91d593c`，不包含未合入的 QSA 提交 `1f405c7`。GDN 运行时代码及测试与原 `eab471c` 逐字节相同；下列 159/164 是拆分前组合的历史验收结果，独立基线的安装态与整模型复验尚未完成，先保持 Draft。
>
> 相关工作：[#421](https://github.com/HYGON-AI/vllm-plugin-das/pull/421) 提供更广的 GDN/FLA 多叶、BoltOPs/AITER 策略。本 MR 是针对当前033与用户提供AITER b9a94d3的单H叶实现，两者不是可同时发布到同一consumer的两个owner；合入时必须统一所有权。本文不声称#421已合入或被本MR完整替代。

本次从028迁移仍缺少的AITER HIP GDN H阶段接线，复用033 Core的完整GDN流水线。量化、模型、缓存调度、checkpoint exporter及不支持形状的计算继续由Core负责。

- 默认关闭，通过`HCU_VLLM_QWEN_GDN_PREFILL_HIP=1`显式开启，支持master回退。
- 仅替换Core流水线的H consumer alias，保留canonical叶函数；不复制模型或整个GDN算法。
- 限定gfx936及已验证的BF16、128维、分组头、64-token chunk、自然对数门控和dense FP32初始状态；未覆盖形状使用预先确定的Core路径，不捕获运行错误后静默降级。
- 发布前检查Core/AITER ABI和所有权，绑定源码及原生模块身份到编译因素，保留进程、fork、重入、部分发布失败检查；通过Adapter公共runner注册接口在Graph replay前检查健康状态。
- 不包含028 BoltOPs原生多checkpoint加速。当前AITER包没有该完整API，继续使用Core exporter。

下列历史验证组合为Plugin官方91d593c及QSA提交1f405c7，加本功能；Adapter flashgap.r3、私有Core MTP配对构建、用户提供AITER b9a94d3的隔离原生r2构建。原始仓库及全局包不变。

当前证据：

- 最新基线29项CPU/包边界回归通过；安装态Plugin payload与5个distribution的原始RECORD检查通过。
- 实际Core完整流水线生成相关联的WY中间张量：TP1/2/4对应的6组长序列及初始状态组合全部通过；6组变输入Graph与eager输出精确一致。长度覆盖1、63、64、65、130、259、2048、8193、16384。
- 数值阈值保持原值：BF16输出atol=.002、FP32状态atol=.0005，rtol=.01。先前独立随机K/W/U测试的FP32差异未消除，记录保留；完整流水线结果不等同所有独立叶输入均已通过。
- Qwen3.8-27B，gfx936 TP2、E5M2 KV、MTP3、MRV2、默认Graph：HumanEval159/164（96.95%）。原始164题，batch64、seed42、max_tokens16384、repeat1、review_timeout30、thinking=false。
- 原始、变内容及聊天前缀均退出0；两个worker均确认启用并调用原生H阶段13200次。服务退出码0，但退出日志存在nanobind引用泄漏提示，保留并单独跟踪，不声称无告警生命周期。
- 30个模型资产运行前后均重新计算摘要，后验与前验完全一致。历史组合完整模型门槛通过；独立基线待复验及远端CI。

本结果仅覆盖上述模型和固定组合，不外推其他Qwen3.8或gfx938，也不声称模型吞吐/精度提升。开发与证据整理使用AI辅助，提交者需审阅。

启动命令（节点验收额外使用只读worker extension记录缓存几何和原生绑定）：

```bash
#!/usr/bin/env bash
set -euo pipefail
ulimit -l unlimited
export HIP_VISIBLE_DEVICES=2,3
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCU_VLLM_QWEN_GDN_PREFILL_HIP=1
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=qwen-gdn-prefill-hip-h
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH=/public/home/muyufan/workspace/vllm_033
export QWEN_VALIDATION_OUT=/public/home/muyufan/workspace/vllm_033/Qwen3.8-27B/gdn-native-20261207-r1/geometry
exec /public/home/muyufan/workspace/vllm_033/.venv-gdn-native-r2-20261205/bin/vllm serve /public/opendas/DL_DATA/llm-models/Qwen3.8-27B --served-model-name Qwen3.8-27B --host 127.0.0.1 --port 10096 --trust-remote-code --tensor-parallel-size 2 --dtype bfloat16 --safetensors-load-strategy prefetch --attention-backend FLASH_ATTN --kv-cache-dtype fp8_e5m2 --kv-cache-memory 8589934592 --enable-prefix-caching --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-num-batched-tokens 16384 --max-num-seqs 64 --max-model-len 32768 --default-chat-template-kwargs '{"enable_thinking":false}' --additional-config '{"gdn_prefill_backend":"triton"}' --worker-extension-cls validation_worker_gdn.GdnEvidenceExtension
```
