# HY4 Flash DFly5 EP8 合成对照

仅供内部性能对照。该配置复用 HY4-Channel 的合成长度 4.0，草稿宽度 5，目标接受率 60%。在本版 vLLM 中按位置给定的接受率是 [1, 1, 1, 0, 0]。实际接受率按服务端计数计算。不得用合成输出评价精度或代替标准拒绝采样的结果。

## 本地依赖

在隔离工作目录中使用与原实验相同的 candidate.py、replay_big.py、serve.py、audit.py 和 godp8b.sh。superdp8b 是包含 EP8 Engram 和 IndexPool 的插件树。脚本校验源文件指纹并拒绝不匹配的输入。需要 gfx938、CPython 3.12 和与原实验匹配的 HCU 容器。

将已授权的 V48 适配层放到工作目录上一级的 peer30/s7/ep8pack46/adapter_extension/src。将服务容器的 deepgemm 包复制到 peer30/runtime/deepgemm，单独将副本的 mega 子目录替换为 V48 dg27h/deepgemm/mega。脚本检查扩展和 d8mega.py 的 SHA-256。私有二进制、权重、同事的源码和客户请求集均需单独提供。

## 生成与启动

在宿主机设置 TOOLS 为当前脚本目录的绝对路径，在准备好的全新工作目录执行。启动前先核对本地容器、模型、分词器和设备编号。

```bash
python3 -B "$TOOLS/stage_dp8_probe.py" superdp8b superdp8d
sed 's/superdp8b/superdp8d/' godp8b.sh > godp8d.sh
python3 -B "$TOOLS/stage_d8_peer.py" .
python3 -B "$TOOLS/stage_ep8_control.py" .
opts=(--tp 1 --dp 8 --ep --dp8-engram --devices 8,9,10,11,12,13,14,15 --port 33590 --budget 128 --seqs 8 --stripe-new --draft-sample greedy --drafts 5)
bash god8peer60.sh valid_d8peer60 "${opts[@]}"
bash god8peer60.sh d8peer60 "${opts[@]}" --start >d8peer60.log 2>&1
```

检查 8 个 rank 的 HY41_COMPARE 结果、图捕获时的占位行标志和合成参数。使用 ep60_replay_big.py 运行原有 D 单测客户端，分别给出两个桶的预热、回放、每个 DP 的命中和抢占记录。首轮保留原模型的专家顺序，不导入其他模型的静态映射。单卡输出 TPM 按八卡总数折算。正式对照使用 god8peer.sh 和 replay_big.py，单独设置全新运行目录，保留标准采样。

## 两档参考接受率

单独使用 256K 和 1M 的 DFly5 实例。参考接受率分别为 69.15% 和 60.84%，平均接受长度分别为 4.4575 和 4.042。位次 1 至 3 必接受，位次 4 的概率分别为 0.4575 和 0.042，位次 5 为 0。实际接受率取计时期间的指标差分。固定 60% 仍可单独用作对照。

在前述 EP8 目录完成分阶段准备后执行以下命令。只在预检通过并确认对应设备可用后执行带有 --start 的命令。

```bash
python3 -B "$TOOLS/stage_reference_rates.py" . ep
python3 -B "$TOOLS/stage_d8_verified.py" .
bash god8verified.sh valid_d8v256 "${opts[@]}"
bash god8verified.sh d8v256 "${opts[@]}" --start
```

此处生成的启动脚本专用于 256K，对应 epq256_candidate.py、epq256_replay_big.py。1M 应配对使用 epq1m_candidate.py、epq1m_replay_big.py 并选择新的实例目录。TP4 另外需要现有隔离实验目录 tp_synth60、tp_ar430、gos60.sh 和 s60 系列脚本。在该目录内执行 `python3 -B "$TOOLS/stage_reference_rates.py" . tp`，生成 goq256.sh、goq1m.sh 和各自的 tpq256、tpq1m 两套文件。

EP8 逐层做真实权重的固定输入对照。八个 rank 取最大相对误差和最差余弦，沿用本地内核的 0.01、0.99995 阈值，超限层保留 DeepEP。已通过的层再核对等价映射与 split64 路径。设备错误、映射不等价、图内首次校验均中止。每个 rank 应有 41 条 QUALIFIED_EP8 记录，检查后端选择是否与其他 rank 一致。当前为恒等专家映射。

实测要披露合成接受率、每档请求数、两轮结果、单卡分母、缓存命中率和抢占次数。探索时同时运行的实例及单档扫描只能作内部结果。正式对照需按测试指南完成独占运行、连续时延达标档位和清单自检。精度须保留未验证说明。

## 对齐 EP8 数值参照和 TP4 小消息通信

该组实验使用 256K 合成接受率 69.15%。先在原有工作目录生成 god8verified.sh 和 tp_q256，分别对应前述 EP8 步骤和 stage_reference_rates.py 的 tp 分支。下列命令只生成独立脚本并做预检，使用新的目录名。每次启动前确认设备、端口、容器和源文件哈希均符合现场部署。

```bash
python3 -B "$TOOLS/stage_decode_variants.py" . native
python3 -B "$TOOLS/stage_decode_variants.py" . tp --drafts 5
python3 -B "$TOOLS/stage_decode_variants.py" . tp --drafts 7
bash god8native30.sh valid_native --tp 1 --dp 8 --ep --dp8-engram --devices 8,9,10,11,12,13,14,15 --port 33640 --budget 128 --seqs 8 --stripe-new --draft-sample greedy --drafts 5
opts4=(--tp 4 --dp 1 --budget 512 --fraction 0.84 --draft-sample greedy --seqs 8)
bash goar6q.sh valid_ar6 "${opts4[@]}" --devices 0,1,2,3 --port 33650 --drafts 5
bash gok7q.sh valid_k7 "${opts4[@]}" --devices 4,5,6,7 --port 33660 --drafts 7
```

通过预检后换用新实验编号并追加 --start。分别配对 epq256_replay_big.py、ar6q_replay_big.py、k7q_replay_big.py。主测试使用原客户端及两轮计时，记录同一容器镜像、真实卡数和已预填数据指纹。

* EP8 启用 native LL 优化，对齐激活和量化参照。保留逐层精度检查与 DeepEP 回退。8 个 rank 应各自核实 41 层的后端选择及映射、分片校验。
* TP4 每轮 5 个草稿加 1 个待验证 token。结合四卡图回放的消息尺寸，给 M 为 6、18、36 的 1536 和 3072 列激活加入 AITER AllReduce。检查每个 rank 的 captured AITER AR 日志。通信重排可能引入 BF16 舍入差异，单算子误差通过仍需模型精度验证。
* TP4 每轮 7 个草稿的对照使用相同的合成接受率和 5.8405 的平均接受长度。它与固定 5 草稿的结果分开列报。比较时检查每轮实际接受长度，另测真实采样。不要将合成数据直接作为线上数据。
* 初始 TP4 和本次 TP4 的最大上下文及并发上限不同。需要归因时在同样的 262144 长度、8 个序列和设备上做单变量测试。

汇总时将每个含 audit.json、trial.json 和 timed/d_only 的实验目录作为参数传给 decode_summary.py。检查未通过的记录只用于排查。独占验收必须按完整客户端协议重新运行。

```bash
python3 -B "$TOOLS/decode_summary.py" results.md t4ref6_256k_1 t4ref7_256k_1 d8native30_256k_1
```
