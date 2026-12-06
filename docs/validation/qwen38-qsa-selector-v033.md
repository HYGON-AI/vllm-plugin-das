# feat(qwen38): restore explicit QSA selector policy on v0.33.0

> 本地完整组合验收通过：HumanEval 158/164（96.34%），达到90%门槛；待维护者审阅及远端CI。

## 完成内容

迁移028提交588881ff9e1943713950c95620267fe6ee92c942中的显式QSA选择开关，在现有das_hcu_qwen4_qsa owner内提供控制，不重复实现已合入的FP8主功能。

- 未设置VLLM_HCU_QSA_FUSED_SELECT时保持官方策略，包括gfx938的BF16大批次选择优化，以及现有FP8选择策略。
- 设置0时使用Core选择器；FP8缓存继续使用原生reader/writer。对Core选出的FP8索引固定顺序，保留重复项与尾部填充，不改变选中多重集合。
- 设置1时显式选择FlashAttention融合选择器；与master或backend冲突时明确拒绝。
- 分别检查selector和reader ABI，支持选择结果的非连续输出，保留动态序列长度的Graph replay。
- 策略与相关源码摘要进入Core正常/AOT编译缓存因素；发布后策略或绑定变化报错，保留fork、重入和部分发布失败处理。
- 保留官方#600、#602、#603：BF16大批次选择、BF16 reader和E4M3缓存支持。E4M3/gfx938的设备验收属于上游结果，本轮没有该硬件上的新增验收。

本MR不包含GDN provider、Core CT INT8 PLE自动选择或新的Adapter改动。

## 配对依赖与范围

本轮模型为Qwen3.8-Flash-Next-Channel-INT8-w8a8，gfx936，TP4，BF16计算、E5M2 KV、MTP3及默认执行图。

验证组合：Plugin官方91d593c加本MR改动，Core6d95a5的MTP配对构建，Adapter flashgap.r3（含PLE检查点补丁[adapter-das#290](https://github.com/HYGON-AI/adapter-das/pull/290)）。Core补丁及构建产物保留节点，本MR不包含Core源码。Adapter #290尚未合入时，需要相应配对构建。

## 启动命令

以下为服务配置；节点验收额外使用只读worker extension记录缓存页与实际QSA绑定，原始命令保留在节点run目录。

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HIP_VISIBLE_DEVICES=2,3,4,5
export VLLM_HCU_QSA_FUSED_SELECT=0
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=qwen4-qsa-e5m2
export HCU_LIGHTOP_PER_TOKEN_INT8=0
export HCU_CONFIG=/tmp/qwen38-core-ple.yaml
cat > "${HCU_CONFIG}" <<'YAML'
version: 1
ops:
  vllm_qwen4_ple_checkpoint: core
YAML
ulimit -l unlimited

/public/home/muyufan/workspace/vllm_033/.venv-qsa-reconcile-20261206/bin/vllm serve /public/opendas/DL_DATA/llm-models/Qwen3.8-Flash-Next-Channel-INT8-w8a8 \
  --served-model-name Qwen3.8-Flash-Next-Channel-INT8-w8a8 \
  --port 10094 --trust-remote-code \
  --tensor-parallel-size 4 --dtype bfloat16 \
  --safetensors-load-strategy prefetch --attention-backend FLASH_ATTN \
  --kv-cache-dtype fp8_e5m2 --kv-cache-memory 8589934592 \
  --enable-prefix-caching --prefix-match-unit 64 \
  --enable-mamba-shared-prefix-checkpoint \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --moe-backend aiter --engram-config.cpu_offload=true \
  --engram-config.embedding_across_dp=true \
  --max-num-batched-tokens 16384 --max-num-seqs 64 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --hf-overrides '{"text_config":{"ple_embedding_dtype":"int8"}}'
```

这里保留显式PLE INT8配置，以隔离Core自动选择功能；没有使用旧版fine-grained/cache-mode参数或强制Mamba物理页。

## 验证

- CPU：188个唯一case通过（187项首次通过；另1项补齐测试进程Core路径后重跑通过，旧失败记录保留）。
- gfx936安装态原生数值及变输入/变长Graph：4项通过，0跳过。
- 实际Core BF16/E5M2构造、真实通信组与共享缓存配置：通过，进程退出0。
- 4个配对wheel的源码、安装payload及RECORD：一致。
- 完整HumanEval：158/164（96.34%），原始164题全部完成审阅。
- 原始、变内容和聊天三组共享前缀检查通过：sibling与cold输出完全一致；warm命中5312 tokens、cold命中0；聊天四个答案均正确。
- 四个worker均确认实际Core selector绑定；hash unit为64，prefix-cacheable Mamba物理页为1600。5312能被64整除、不能被1600整除，确认细粒度共享前缀复用。
- 服务正常退出，returncode=0；142个模型资产在运行前后重新校验，manifest SHA256完全一致。

精度协议固定为用户原始脚本，完整164题，batch64、seed42、max_tokens16384、repeat1、review_timeout30、thinking=false，门槛90%。本MR未修改评测脚本或评分标准；没有性能提升或精度提升的对照结论。

仓库中的紧凑证据为 `docs/validation/evidence/qwen38-qsa-selector-v033.json`，绑定8个改动文件的SHA256、4个配对wheel及模型资产manifest。运行目录为 `/public/home/muyufan/workspace/vllm_033/Qwen3.8-Flash-Next-Channel-INT8-w8a8/selector-core-reconcile-20261206-r1`；组件原始记录在 `evidence/qsa-reconcile-20261206`，保留了首次AOT环境配置失败及修正后的结果。

可复查的组件命令（在节点workspace目录）：

```bash
# CPU：生产源码及真实Core编译接口；修正环境后重跑同一AOT case
HCU_ADAPTER_HOST=none VLLM_PLUGINS=none HIP_VISIBLE_DEVICES="" \
  VLLM_TARGET_ROOT="$PWD/vllm" ORDER_JUNIT=evidence/qsa-reconcile-20261206/cpu.xml \
  .venv-core033/bin/python -I -S evidence/qsa-reconcile-20261206/cpu.py
HCU_ADAPTER_HOST=none VLLM_PLUGINS=none HIP_VISIBLE_DEVICES="" \
  VLLM_TARGET_ROOT="$PWD/vllm" ORDER_JUNIT=evidence/qsa-reconcile-20261206/cpu-aot-r2.xml \
  .venv-core033/bin/python -I -S evidence/qsa-reconcile-20261206/cpu-aot-r2.py
# 原生/Graph及真实构造检查，使用已审计的安装态组合
HIP_VISIBLE_DEVICES=7 VLLM033_HCU_TEST=1 HCU_V033_VERIFY_INSTALLED=1 \
  VLLM_HCU_QSA_FUSED_SELECT=0 HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=qwen38-qsa-fp8 \
  HCU_CONFIG="$PWD/evidence/core6d95-ple.yaml" \
  .venv-qsa-reconcile-20261206/bin/python -E evidence/qsa-reconcile-20261206/native.py
HIP_VISIBLE_DEVICES=7 VLLM_HCU_QSA_FUSED_SELECT=0 \
  HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=qwen38-qsa-fp8 \
  HCU_CONFIG="$PWD/evidence/core6d95-ple.yaml" \
  .venv-qsa-reconcile-20261206/bin/python -E evidence/qsa-reconcile-20261206/constructor-core.py
```

以上命令会重新生成对应日志/XML；复验时请另设输出目录以保留已有原始证据。新CPU文件由现有portable列表自动发现，原生文件带hcu marker，仅由gfx936设备tier选择；未修改CI选择或放宽结果门槛。

HumanEval调用（服务启动后，在新的评测输出目录执行，脚本保持用户原版）：

```bash
ROOT=/public/home/muyufan/workspace/vllm_033
# 先进入新的输出目录，再运行，避免覆盖原始结果。
MODEL_NAME=Qwen3.8-Flash-Next-Channel-INT8-w8a8 \
MODEL_PATH=/public/opendas/DL_DATA/llm-models/Qwen3.8-Flash-Next-Channel-INT8-w8a8 \
PORT=10094 BATCH_SIZE=64 MAX_TOKENS=16384 SEED=42 LIMIT=None \
QWEN_EVAL_RUN="$PWD" PATH="$ROOT/.eval-bin:$PATH" \
  bash "$ROOT/transfer/eval_qwen38.sh" false humaneval
```

## 已知边界

索引排序不解决TopK截止点同分问题；原始失败记录保留。整模型结果仅适用于上述固定组合和模型，不能外推为全部Qwen3.8或gfx938已验收。

开发与测试整理使用AI辅助，提交者需审阅改动和验证记录。
