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
