# DeepSeek V4 Flash Channel INT8：NMZ 与 811 验证记录

## 范围与结果（2026-12-12）

| 环境 | 原参数服务 / main+MTP Graph | 两轮实际64并发 | HumanEval pass@1 | stop / max_tokens / 请求错误 |
| --- | --- | --- | --- | --- |
| nmz105，gfx938，8×95.98GiB | 通过 | 128/128，每轮峰值64 | 162/164，98.780488% | 163 / 1 / 0 |
| 811，gfx936，8×63.98GiB | 通过 | 128/128，每轮峰值64 | 161/164，98.170732% | 162 / 2 / 0 |

两机使用同一份3729个Python文件的冻结源码；native库按真实架构分别配套。
nmz失败题为/93、/145，/145截断；811失败题为/32、/132、/145，后两题截断。
完整164题、每题一个样本，无缺题、重复题或请求错误，没有重采样或修改答案。
EvalScope退出0，但两次严格全stop审计均退出1。用户明确接受上述实测精度并
授权提交；该授权不改变截断记录，不代表严格审计、全仓门禁或所有发布门已通过。

## 实现与依赖

- Plugin：精确的gfx936/gfx938、EP8、top6、SiLU clamp10 Channel INT8准入。
  只接受公共AITER Triton计划，传入`gemm1_limit=10`；缺失计划时拒绝，不能
  静默走不带clamp的整调用fallback。六个本地EP用例和十八次变输入Graph重放
  检查的是专家局部输出，不外推为独立的八rank collective数值证明。
- Adapter：保留真实HCU身份，通过已有OOT入口委托Core的C4索引器，保留
  压缩器写K、source-owned FP8布局、cache/gather/top-k和Graph所有权。
- gfx938原生prefill：配套Adapter通过显式Core逐次调用入口选择LightOp；
  gfx936不启用该provider，也不扩大AITER全局架构白名单。
- 私有Core依赖：主模型/MTP scale注册名解析、INT8 linear前导维度处理、
  `prefill_logits_provider`入口、实际scorer对应的reduced decode工作区，以及
  Graph profiling后常驻显存进入KV预算。两公开仓不能单独提供这些修复。
  私有Core源码和native二进制不在本PR发布范围。
- nmz每shard补计约3.79GiB profiling后常驻显存；811约0.46GiB，自动KV预算
  约20.14–20.20GiB。811 C4 decode profiling工作区为16MiB，未手工限制KV。

## NMZ 原参数配方

已使用相同checkpoint的本地路径替换模型ID，并设置测试endpoint；下列公开ID
配方保留真实运行的计算参数。NMZ没有显式设置max-model-len或显存利用率。

```bash
export VLLM_PLUGINS=hcu_adapter
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
vllm serve hygon/DeepSeek-V4-Flash-Channel-INT8-w8a8 \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --distributed-executor-backend mp \
  --quantization compressed-tensors --tokenizer-mode deepseek_v4 \
  --attention-backend FLASHMLA_SPARSE --moe-backend aiter \
  --kv-cache-dtype fp8_ds_mla --block-size 256 --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":false}' \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --max-num-batched-tokens 16384 --max-num-seqs 64 \
  --host 127.0.0.1 --port 8204 --served-model-name default_model
```

## 811 原参数配方

```bash
export VLLM_PLUGINS=hcu_adapter
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
vllm serve hygon/DeepSeek-V4-Flash-Channel-INT8-w8a8 \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.94 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --distributed-executor-backend mp \
  --quantization compressed-tensors --tokenizer-mode deepseek_v4 \
  --attention-backend FLASHMLA_SPARSE --moe-backend aiter \
  --kv-cache-dtype fp8_ds_mla --block-size 256 --enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":false}' \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 64 \
  --host 127.0.0.1 --port 8204 --served-model-name default_model
```

## 验证口径与证据

- 容器`gf_test_vllm_033_1130`；Torch `2.13.0+dtk2610.2611271203.ga917fe`，
  Triton `3.7.0+dtk2610.torch2130.2611251948.g0d7c9c`；各架构使用已记录的配套native。
- EvalScope 1.15.1，HumanEval164，batch8，seed42，temperature0，top_p1，
  max_tokens30000；隔离scorer执行时限4秒。811 SDK timeout为null。
- 811：CPU显存记账2项、scorer策略2项、MQA eager/Graph48项、INT8 linear96项、
  C4 padding/aligned/packed Graph及expert变输入Graph均通过。
- 两机prefix命中增量均为129024/131072 token，没有改为低并发通过压力门。
- 两机最终运行无OOM/EngineDead或请求错误。811评测后的停止是本轮脚本清理；
  shutdown的nanobind引用泄漏警告保留，不声称已修复。
- 这是源码overlay验证，不是新wheel重新安装验收；没有完整65536-token边界请求
  或吞吐提升对比，不能据此宣称性能提升或所有模型/架构通用支持。
- Adapter已执行的大范围门禁仍有未通过项，含缺少依赖与其他路径失败；尚未逐项
  在干净基线复现，不能全部称为既有问题。详见本次PR门禁说明，不宣称全仓绿色。

证据ID：nmz的`graph-persistent-memory-candidate-nmz105-20261212_015417`，
811的`nmz-final-source-811-20261212_125725`。完整预测和review的SHA256分别保存在
对应`accuracy-audit.json`，源码清单和native来源与实际服务命令一并归档。

## PR #656 风险回归补强（2026-12-14）

- **P2：gfx936 设备测试漏收。** `device` tier 原来只扫描顶层测试，导致
  `gfx936/test_deepseek_v4_int8_bw1000_hcu.py` 不属于任何实际设备任务。
  现在同时扫描 gfx936 子目录；架构分类回归要求 gfx936/gfx938 的专属测试
  只进入各自设备 tier，不混入另一架构或 portable。严格拒绝 skip 的门禁不变。
- **P3：数值覆盖不足。** 保留原有精确 clamp 用例，另加专家维和输出通道维
  同时变化的正 FP32 scale、正负 gate/up、非均匀第二投影通道权重，以及独立
  Torch 动态 INT8 量化参考。四种错误 scale 广播和移除 clamp 的负对照必须
  被数值门禁识别；执行前后 scale 必须逐值不变。
- 原始用例仍要求数值完全一致。新增非均匀用例要求 rtol/atol 各 0.02，
  非零参考的相对 L2 小于 0.02；全非本地路由要求输出精确为零。所有变输入、
  变路由 Graph 重放必须与同输入 eager 逐值相等，而不是只比较两次重放。
- 补齐缺失计划、ASM/CK/MOE_C 计划、shuffle 布局、未验证拓扑及其他激活参数
  的拒绝回归；确认既有 clamp10 路径仍然 fail-closed，不调用无 clamp fallback。
  本轮没有确认新的 P1 缺陷，也没有修改生产专家内核、量化 dtype 或后端选择。

CPU 准入、派发、公共 AITER、provider 和既有 clamped INT8 回归 **245 passed**；
CI 架构分类、mixed-tier 和 release selection 回归 **27 passed**。设备测试实际
清单确认 gfx936 和 gfx938 分别进入 `device` 和 `device-gfx938`。

nmz10 的空闲物理 GPU7（真实 gfx938），容器 `gf_test_vllm_033_1130_2`，
最终严格 `-m hcu --strict-markers` 回归 **2 passed、零 skip**：两个独立子进程
共 12 个本地 EP 用例、36 次变输入/路由 Graph 重放。原始精确参考和新增
非均匀参考均通过，负对照均被识别。仅暴露 GPU7，没有停止或复用 GPU0 的工作。
这是 PR Plugin 源码在已安装 Core/Adapter/native 上的组件验证，并非原模型
冻结全栈、完整 TP8 通信或新增 wheel 的验收。

811 的主机名 `m09r3n08` 在当前环境无法解析，因此本轮没有重跑 gfx936 真机；
CI 已收集该测试不等于它已在设备上通过。此前两机 HumanEval、截断及源码 overlay
验收边界保持原样；本轮没有重跑整模型 TP8、HumanEval、65536-token 边界或
重新安装 wheel 的全栈 CI，不把组件回归外推为这些门禁通过。

证据位于独立工程的 `run/pr656-review-fixes-20261214/`，保留初始环境配置错误、
全非本地路由导致相对误差分母为零的测试迭代记录，以及最终日志和源码摘要。
