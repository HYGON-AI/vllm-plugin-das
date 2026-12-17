# 长输入分词的独立 CPU 对照

只用客户工具生成的合成文本。每桶取 c1 第一轮与 c8 第二轮各 8 条不同输入，依次比较单次完整分词、8 线程分块、8 线程分块并复用上一条输入的相同前缀。按请求轮换两种分块路径的测试顺序。每个结果均和完整分词的 ID 列表逐个比较。没有使用模型、图、GPU、KV 缓存或推理服务。没有改动客户客户端或数据集。

| 负载 | 通过的输入 | 8 线程分块中位数 | 复用中位数 | 首次无复用 | 平均复用的 ID 比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256K | 16 | 83.264 ms | 32.394 ms | 65.035 ms | 89.80% |
| 1M | 16 | 156.733 ms | 36.134 ms | 108.894 ms | 93.18% |

两列中位数与复用比例均不计首条。原始时延见 result.jsonl。复用比例只描述 CPU 分词工作量，与前缀 KV 命中率无关。样本很少，主机状态可能改变耗时，不能据此预测 RPS。测试只处理模板前的原始 prompt 文本，不包含渲染、HTTP、调度或模型执行。

按经校验的分词配置切分，复用条件为前一个请求中从头逐段逐字相同。首个不一致的块及其后的所有块、每次输入的最后一块始终重新计算。保留容量不超过一条请求的 1,048,576 字符与 393,216 个 ID。明文只驻留单个测试对象的内存，结束时清空。只在专用的合成数据进程使用。当前版本 vLLM 的 render_chat_async 在分词后才应用 prompt_extras，分词方法内部不能凭 prompt 缺少 cache_salt 来判断允许跨请求复用。该原型保持离线，未接入服务或计分流程。

从实验目录执行 CPU 单元检查，可覆盖输入变化、空字符串、文本边界移动、输出列表修改、并发和清空。为复现计时，需要在包含 ref_tokenizer 和 prep 的独立目录运行，PYTHONPATH 指向 pdbench127。仅访问 kit 的合成数据。

```bash
python3 -B text_prefix/check_previous.py
A="$PWD"
cd "$BENCH_ROOT"
ROCR_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' \
  TOKENIZERS_PARALLELISM=false PYTHONPATH="$A" nice -n 17 python3 -B "$A/text_prefix/bench.py"
```
