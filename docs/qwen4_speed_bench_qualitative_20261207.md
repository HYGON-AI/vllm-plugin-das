# SPEED-Bench qualitative / native MTP3 / BS1 — 2026-12-07

用户参数 temperature=1.0, top_p=0.95, top_k=20；40 requests, seed42, two warmups, output1024, ignore_eos=true.
本次是官方 nvidia/SPEED-Bench v1.1 qualitative 的**可访问子集**，不是完整数据分布。revision fa4e669bee2a4393c56aa8ed05a7c667897f9590 原始880条中，208条依赖受限cais/hle来源，当前无访问授权，原始全量准备失败记录保留。原始880条按seed42打乱后排除这208条，从剩余672条取前40条，然后由官方vLLM loader再次按seed42打乱这40条的请求次序。无按性能或长度筛选。使用官方Gym resolver还原选中提示词，named test split以streaming读取后物化，避免下载不使用的train；未改提示词、未截断或补齐。官方loader仅使用第一轮user提示词。本次输入自然长度 32–2450 tokens，均值 358.77，因此不是固定8192输入测试。

纯decode TPS = 1000 / official meanTPOT = **176.222665 token/s**，meanTPOT **5.674639 ms**。官方整体output throughput 168.190421 tok/s，包括prefill和基准总wall time，不用作纯decode目标。

原生MTP每步3个草稿。接受草稿/step **1.220041**；含bonus的官方acceptance length **2.220041**；草稿接受率 40.6680%。2.25是用户参考值，从未作为强制接受率或合成配置。计数为官方benchmark窗口，聚合发布可能跨请求边界，非精确逐请求/逐step轨迹。

权重与优化recipe：W8A8 slimquant模型，目标head完整BF16 logits（温度1使certified greedy head及greedy rejection快捷路径不准入）；私有learned MTP INT8 prefix131072 head、native默认greedy draft proposal；QSA combo、M4 QKV/conv支持。禁止周期或合成投机。HIP_GRAPH_ACCUMULATE_DISPATCH=0，共享专家多stream关闭。certified head选中次数在本次benchmark前后增量为0。冷启动HumanEval smoke10=10/10，本次无完整164评测。

命令、完整stdout、详细JSON、runtime/audit、原始counter及dataset audit均在 `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/speed-bench-native-mtp3-094718`。服务保留在 `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/speed-bench-native-mtp3-094718/native-mtp3-speed`。vLLM源码diff SHA256保持032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b，未修改vLLM。

这项测试的自然输入长度、sampling和MTP深度不同于固定8K随机token/温度0/MTP2及自建prose/code workload；不能将数值差异归因于单项kernel收益，也不代表固定8K真实请求500TPS目标已达成。完整SPEED-Bench分布测试仍需授权访问其官方HLE来源或合法提供对应数据。
