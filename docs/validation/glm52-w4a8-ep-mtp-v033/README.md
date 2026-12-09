# GLM-5.2 Channel INT4 W4A8：TP8 EP MTP3

依赖同仓 feat/glm51-w4a8-ep-mtp-v033 的共用实现，不重复提交运行时代码。

本次保留 Core 模型、CT/SlimQuant checkpoint 加载与 TP/EP 管理。
Adapter 增加目标 SlimQuant GLM 的 TP8+EP、MTP3 准入与 Core MTP 注册；
多 token DSA decode 调用 HCU Core 的 SHUFFLE paged logits。
Plugin 使用 AITER auto policy，并严格接纳 moe_c/marlin、asm/raw、triton/raw 三组返回契约。
选择 AITER 不表示每个形状都执行 ASM；服务日志存在 config-miss Triton fallback，无性能收益声明。

运行来源：Core 6d95a597b81ebbdb8e5ac4eb561f7b9baf09ff51，
Adapter ea2348d8bd72c77709eece2565f0976deccd6968 加工作区差量，
Plugin 1c2cacd9672102c867465d93eb94d5535b5ad520 加工作区差量。
历史运行采用源码覆盖及已安装 native 库，并非原始官方 Core，也不是最终 wheel 安装验收。
本次提交在新目标分支整理，未重跑该新组合的整模型验证，旧分数不等价于新 head 通过。
原运行未绑定源码/权重/native 的完整内容指纹；当前哈希只能绑定保留证据，不能补造历史来源。

CPU 接缝回归：Adapter 3 passed，Plugin 6 passed；生产调用体参与测试，native packing/执行 leaf 使用替身。
现有 Adapter vLLM-host 测试在 HOSTnone 下跳过，不作通过计算。
未验证028等价、长上下文、工具调用正确性、性能、公开reload与干净退出。
AI辅助整理实现、测试和验证记录，原模型运行由用户执行。

## 启动与完整精度

服务 run/20261207_165923，Application startup complete。实际 max_seq_len=32768；脚本默认131072并非此轮有效值。
模型路径：/public/opendas/DL_DATA/llm-models/hygon/GLM-5.2-Channel-INT4-w4a8。

```bash
export VLLM_PLUGINS=hcu_adapter
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_KV_CACHE_LAYOUT=HND
python -m vllm.entrypoints.cli.main serve MODEL_PATH \
  --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 \
  --served-model-name default_model --trust-remote-code \
  --enable-expert-parallel --distributed-executor-backend mp \
  --dtype bfloat16 --safetensors-load-strategy prefetch \
  --attention-backend FLASHMLA_SPARSE --moe-backend aiter \
  --all2all-backend allgather_reducescatter --kv-cache-dtype fp8_ds_mla \
  --block-size 64 --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":false}' \
  --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 \
  --no-async-scheduling --max-model-len 32768 \
  --max-num-batched-tokens 16384 --max-num-seqs 64
```

HumanEval：151/164，92.07%，pass@1=0.9207，164/164已完成、0错误。
评测 run/glm52-accuracy-20261207_171453/20261207_171515。
EvalScope1.15.1、batch8、seed42、temperature0、top_p1、max_tokens30000。
原始报告见 humaneval.json，SHA256=bb6a51dbde8cb902708a8b26a30a7655e5b57dde99dcddae9d50adcc86a0d8f4.

```bash
evalscope eval --model default_model --api-url http://127.0.0.1:8202/v1 --api-key EMPTY --eval-type openai_api --generation-config '{"max_tokens":30000,"temperature":0,"top_p":1,"timeout":6000}' --eval-batch-size 8 --limit 164 --datasets humaneval --seed 42 --work-dir ./glm52-accuracy
```
