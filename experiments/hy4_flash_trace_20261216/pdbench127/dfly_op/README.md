# DFly5 隐状态修正和词表投影

单 D 256K 诊断采样，DP0，5 次解码。输入为当前 W4A8 服务的在线上下文，诊断与客户计分分开。measure_chain.py 按相同 stream 的下一次调用区分目标模型采样和草稿 ArgMax。只识别本轮使用的矩阵库符号，无法识别的配置需要重新查看 trace。

- d256k.json 中目标投影 5 次，3.97 ms。草稿投影 25 次，19.50 ms。ArgMax 25 次，1.69 ms。5 个草稿位置之间有依赖。第 j+1 次修正要用第 j 次预测 token 的嵌入，不能在不改变算法的情况下直接把五次投影合为一批。
- [vLLM 草稿生成](https://github.com/vllm-project/vllm/blob/39507ffb479aedcf22969054ac34ab4a63722d37/vllm/models/hy_v4/common/dfly_speculator.py#L92-L99) 和 [SGLang 草稿生成](https://github.com/sgl-project/sglang/blob/2abe3d0679338ca2ce81f722ad8ec0580c2093c2/python/sglang/srt/models/hunyuan_v4_flash_dfly.py#L265-L290) 也逐次使用上一个 token。当前 TP1 每路都拥有完整词表，不需要在 TP 组交换候选。
- 两个 RMSNorm 和拼接共 425 次，2.66 ms。新候选使用 2 × batch 个 Triton 程序，一次发射生成 6144 维拼接结果，兼容草稿隐藏状态的非连续行。只在显式 HCU_HY4_FLASH_DFLY_PAIR_NORM=1、TP1、1 到 11 行、3072 维 BF16、无梯度、未被编译器追踪且层参数匹配时选择。关闭时沿用旧实现。
- 127 容器的 Triton 解释器默认对 BF16 转换截尾。前期解释器对 BF16 乘法进行了整数运算，已将两操作数转回 FP32 再乘。cpu.jsonl 保留改动后默认解释器的差异。rne.jsonl 另用测试进程内的 PyTorch 近偶舍入模拟 BF16 转换，共 933888 个元素相同，包含非连续输入、全零行、较大和较小值。没有变更库文件。compile_pair.py 离线编译成功，目标 gfx938，wave64，4 warps。尚未验证卡上规约顺序、图回放、后续 token 及服务性能，不计作收益。

在本目录中运行以下命令。最后一条使用设备，需与服务和计分分开。

```bash
python3 -B check_pair.py
python3 -B check_pair.py --cpu-rne
python3 -B compile_pair.py
python3 -B check_pair.py --gpu
```

## 词表投影微基准

127 的模型索引显示 lm_head.weight 为 BF16 [120832, 3072]，占 742391808 字节，每个 DP 副本独立计算，服务输出分数为 FP32。probe_head.py 比较现有 torch.mm、先补行到 16 再裁切、六档 Triton BF16 输入/FP32 输出。每次按原始词表顺序保留全部 FP32 分数。只对不同的 tile 做比较，不合并五次有依赖的调用。

- 无参数模式仅离线编译，六档都产生了 gfx938 的 HSACO。compiled_head.jsonl 中 bytes 是编译产物字节数。
- 在隔离的单卡空闲窗口运行 python3 -B probe_head.py --gpu-model /model_copy/Hy4-flash-Channel-INT4-w4a8。从本地权重读取真实词表，输入使用合成隐藏状态。输出包含不同分数数目、最大绝对差、ArgMax 差异、矩阵乘和包含选词的时间中位数。不同的规约顺序可能带来数值误差，不能仅凭计时替换线上算子。

12 月 17 日换服务期间的隔离单卡检查由上级目录的 probe_gap.py 执行。check 只核对 127、本次容器、安装文件和校验值。run 会取得与客户工具相同的独占锁，并要求上一组 P 已释放，连续两次确认无占卡任务。每项用单独一个进程，最多占一张卡。gpu.jsonl 和 head.jsonl 的原始值、编译目录与各项 stderr 独立保存。运行 python3 -B assess_gpu.py 结果目录 可整理同形状对照。速度按基线耗时除以新耗时计算，最快变体与全部 FP32 logits 相同的最快变体分列。一次形状测试只代表覆盖样本中的精度。
