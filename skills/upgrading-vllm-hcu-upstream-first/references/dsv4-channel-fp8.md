# DeepSeek-V4-Flash-0731 Channel-FP8：28→33 适配

## 官方优先与归属

Core 固定 `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`，源码零修改；保留官方
V4/DSpark、CT Linear、TP/EP loader、调度、采样、KV 和 parser。
Adapter 提供 gfx938 身份、all-to-all 注册桥、C4 NORMAL logits/reduced workspace 委托。
Plugin 生产代码仅在 `adapter_extension`；不是旧根目录 `vllm_hcu` 包的迁移结果。
仅资格化 nmz10 gfx938 / TP1 / DP8 / EP8 / PP1 / PCP1 / DCP1 的 FP8 模型，非 INT4/INT8。

| 特性 | 28 来源 / v0.33 实现 |
| --- | --- |
| scale 加载 | `7a0e4e84ece0f5a5509c314296a0b7e48fb20d42` → [限定作用域 alias](dsv4-channel-scales.md)，保留真实 Core loader |
| DeepEP auto | `1228d9e6c37ab883d8c2e30f072c9bc9cdcabe0e`、`2434b9b64c6dddeb654122e3c0882a5a0147922f` → [HT/LL 与私有 V2 capture 生命周期](dsv4-deepep-auto.md) |
| LL cleanup | `2f876dd5d5961cd240b4f4f8d6f0eb045967429b`（#405）→ 按真实 top-k6 清共享 buffer，并进入 Graph |
| DSpark | `7a0e4e84` → [draft 私有 AG-RS](dsv4-dspark.md)，不修改 target communicator |
| 激活/缓存 | 按0.33接口新接线：lazy entry、精准模型/量化 owner、runner factory、源码 compile factors |

激活只接受 epoch-zero vLLM0.33；核对原始模型注册 owner，冲突或接口变化立即失败。
compile factors 绑定全部相关 Plugin 及 Core capture/context/config/communicator 文件；
Adapter 另绑定 C4 与官方算子源码。不能偷偷覆盖外来 owner 或复用其他实现的编译缓存。
扩展发现保持 lazy；先安装配套 Adapter，再安装 Plugin。回滚时恢复两仓匹配版本并重启，
不能在运行中切换 quantization/backend 或复用未知实现缓存。

## PR #654 的交付组合

保留 `342ba5282c29cc73b31953cec2e5251fe3d428b4`、
`b5a14c0b94c963d92e2ed7fce2dd2652dc12a9a4` 两笔原提交，追加测试拆分和验收文档，
不重复提交另一套生产实现。`adapter_extension` 与已验收 Plugin
`ef2957f3684f9ed797d8b3f389cabb32e245c48d` 的 Git tree 完全相同。

配套 Adapter 使用 `62f4631201087d056641d49d92e295051cac73ac`，需单独提交 Adapter PR；
Plugin PR 不包含也不能代替该依赖。相比此前的 `23bccebe`，该版本还保证非 V4 模型、
不匹配几何和禁用算子先返回，再读取 V4 并行配置，并包含相邻模型回归。
先合入/安装配套 Adapter，再安装本 Plugin；Core 保持上述固定版本且源码零修改。

下文服务与精度来自已冻结的 `ef2957f` / `62f4631` 组合及其原始证据，
不是此次补充提交重新采样的分数。补充提交仅改变测试和 Markdown；生产目录 tree
一致性及提交态 CPU 回归另存工程 `run/pr654-supplement-20261212/`。
不得将历史 `157/164` 与最终 `158/164` 两轮证据混写。

本次补充提交的定向 CPU 回归：253 passed、380 subtests passed、4 skipped，
覆盖 V4/DSpark、相邻 V4.1/HY4、打包边界、CI 选测与 Adapter ops；
设备依赖的 skipped 不计为 GPU 通过，未重新执行服务或 HumanEval。

## 原始启动命令

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200
vllm serve hygon/DeepSeek-V4-Flash-0731-Channel-FP8-w8a8 \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.85 --data-parallel-size 8 --enable-expert-parallel \
  --distributed-executor-backend mp --tokenizer-mode deepseek_v4 \
  --all2all-backend deepep_auto --moe-backend deep_gemm \
  --kv-cache-dtype fp8_e4m3 --block-size 256 --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --max-num-batched-tokens 8192 --max-num-seqs 64 --max-model-len -1
```

不换后端、不降 KV 精度、不减上下文/并发、不关 Graph。测试仅追加 localhost、端口、
别名并映射本地权重；`max-model-len=-1` 实际解析为1,048,576，不等于已压测1M请求。

## 2026-12-12 验证与验收

模型工程 `vllm033-DeepSeek-V4-Flash-0731-Channel-FP8-w8a8/run/` 内保存完整证据：

| 项目 | 结果 / 证据 |
| --- | --- |
| 组合 CPU | 260 passed、380 subtests passed、4 skipped；`core-zero-20261212/cpu-integrated-final.xml` |
| C4 GPU | 16组数值+变输入Graph通过；`core-zero-20261212/c4-numeric-graph-2.json` |
| 原命令服务 | Ready、主/DSpark FULL Graph、真实生成；`serve-20261212_142655-379978/` |
| 功能 | reasoning=391、get_weather(Beijing)、prefix命中增6144、DSpark接受token；同目录`http-features/summary.json`，聚合指标不逐请求归因 |
| 28精度 | 156/164 = 95.12%；`baseline-wait-fixed-20261212_1347/service/generation/report.json` |
| 33精度 | 158/164 = 96.34%；`accuracy-20261212_143749-459856/generation/report.json` |
| 对照 | +2题 / +1.2195个百分点；`final-serial-20261212_1414/comparison.json` |

完整HumanEval164题，每题1样本，temperature0/top_p1/seed42/max_tokens30000/并发8，
reasoning_effort=low。数据集commit `b9453e8f1865df0a0057a1383767caa400acfbcf`；
EvalScope1.15.1 checker，每题无网络/无GPU/非特权只读容器、4秒限时。
两版 collector、请求、评分镜像和checker字节相同；生成前后源码冻结，不重采样、
不删题、不修答案。33的1/76/116/127/134/145六题无最终代码，全部计失败；其中
116/127/134相对28逐题退步，总体增加2题不等于统计显著的质量改进。
按用户28基线验收，不另设绝对95%线。

复现：工程内 `bash acc.sh`；28使用 `tool/run_baseline_028.sh` 的原安装态包，启用
`hcu,hcu_model,hcu_ops` 三个入口，不叠加33源码。宿主以
`bash tool/finalize_humaneval.sh <generation目录>` 隔离评分，再调用
`tool/compare_humaneval.py --baseline <28目录> --candidate <33目录> --output <新报告>`。
28/33串行占用原命令所需8卡；本轮结束后8卡显存0%。

## 保留的边界

这是源码Python+既有native组合，不是独立安装态服务或native重编译验收。
私有wheel构建/归属通过：Adapter379、Plugin350个Python文件字节一致，使用`--no-deps`；
不据此宣称依赖解析通过。4项CPU skipped为设备依赖用例，不算GPU通过。
未覆盖其他架构/拓扑、热更新、expert offload/reload、1M极限请求或调优吞吐。
历史 pinned-host/UVA OOM 未根因闭环；本轮退出仍有nanobind/进程清理警告。
评测退出1是缺最终代码，非服务推理崩溃。28首次scale KeyError源于漏启用general入口，
修正后才得出本表基线。含Core差量及修复前历史结果不替代本次验收；AI辅助分析已披露。
