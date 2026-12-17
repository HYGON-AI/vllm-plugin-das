# HY4-Flash 单 P 的长输入 token 准备

本次只分析保存的 trace、回放 CPU 操作。没有启动服务，没有新增客户 pdbench 分数。新版 ef0832 启动时的 0x29 仍需独立排查。这项改动与 MegaMoE 故障无关。

## 证据

从两个旧版样本中各取 16 个 rank、5 个完整步骤。1M 样本启用离线 EPLB，256K 样本启用就近绑核。两次实验还有其他差异，不能把组间差距单独归因于桶长、EPLB 或 NUMA。

| 旧样本 | CPU 准备区间中位 / P95 | GPU 写入中位 | 早晚 rank 的准备时差均值 | 进入步骤至哈希前新增时差均值 | 首次 Engram 通信提交时差均值 |
|---|---:|---:|---:|---:|---:|
| 256K | 10.22 / 17.48 ms | 0.091 ms | 2.63 ms | 8.08 ms | 13.45 ms |
| 1M | 34.54 / 44.35 ms | 0.115 ms | 26.24 ms | 46.66 ms | 87.20 ms |

Core 0.33 的 model_runner.py 在 add_requests 中提供完整输入 ID。states.py 的 RequestState.apply_staged_writes 依次更新 total_len、all_token_ids、num_computed_tokens。即使前缀缓存命中，后续步骤也可能读取完整历史。候选保留所有 token。

trace_writes.py 按 CPU 调用与设备 kernel 的 correlation 关联每步 5 次写入，检查前 4 次 grid 形状及第二次写入前的 4 个 aten::slice。第三个 slice 结束到第四个开始覆盖 payload 的准备过程，可能含 Python、分配、被调度等待和 profiler 开销，不是纯粹的类型转换计时。GPU 设备写入取第二次 _apply_write_kernel 的持续时间。两者不能直接相加来预测整机耗时。

analyze.py 按样本和步骤匹配同一对最早与最晚提交 Engram ID 交换的 rank，计算后者减前者的有符号差。1M 五步的准备时差分别为 20.40、31.83、22.84、23.91、32.21 ms。该时差已包含在哈希前的新增时差中。256K 有一步占了大部分差值。样本量有限，不能把时差当作可回收的时延。

## CPU 对照

取存档 buffer_utils.py 的 stage_write、copy_to_uva、clear_staged_writes 三个方法原样回放。目标缓冲区由 NumPy 数组代替，不含实际 UVA、驱动、设备写入和通信。每个尺寸各 3 轮预热、15 轮计时，按固定种子打乱顺序。每次校验全部 ID 顺序和 int32 值。CSV 中负数轮次为预热。以下为 Python 3.11.6 / NumPy 2.4.6 的中位数，包含拼接、转换、CPU 拷贝和清空列表，单位为毫秒。

| 新请求数 × 每条输入 | 原生 Core | array 对照 | C 扩展 |
|---|---:|---:|---:|
| 3 × 103680 | 6.802 | 3.129 | 2.373 |
| 4 × 103680 | 8.748 | 4.086 | 2.790 |
| 5 × 103680 | 13.440 | 5.853 | 3.663 |
| 2 × 306688 | 15.821 | 6.886 | 4.759 |
| 3 × 306688 | 20.938 | 10.644 | 7.011 |

另用 Python 3.10.11 / NumPy 1.26.4 交叉验证。两种解释器共 540 次回放含预热。目标 Python 3.12 需要在容器内重新构建、回放并检查 16 个 rank，不能复用其他版本的二进制。

## 复核和集成

在 token_ids 目录下执行。REPO 为候选仓库，OUT 为新建的独立目录，GPU_CORE 为存档 vllm/v1/worker/gpu 目录。两个 CAPTURE 路径各含 16 份 torch trace。P1M 对应 trial_pmapencode_1m_p，P256 对应 segment_pn1encode_256k_p。

~~~bash
export PYTHONPATH="$REPO/adapter_extension/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 build.py "$OUT/ext"
python3 replay.py "$GPU_CORE/buffer_utils.py" "$OUT/ext" "$OUT/replay.csv"
python3 ../mls16/arrival.py "$P1M" "$P256" > "$OUT/arrival.csv"
python3 trace_writes.py "$P1M" "$P256" > "$OUT/writes.csv"
python3 analyze.py "$OUT/writes.csv" "$OUT/arrival.csv" "$OUT/joined.csv"
python3 overlay.py "$VARIANTS/p_n1_ef0832" "$OUT/p_ids" "$REPO"
~~~

overlay.py 只在验证过的 N1 目录副本上添加接入点、packed_ids.py 和针对当前解释器构建的扩展。保留原始清单与启动器。需有对应 CPython 头文件和 C 编译器。主机端只验证了构建与导入，没有把新清单加入生产启动器。服务验证时应在解决 ef0832 启动故障后，使用同一份新目录和同一清单分别测试以下路径。

- 不设 HCU_HY4_FLASH_P_PACKED_IDS 走原路径，值 1 保留 array 对照，值 native 选择实验扩展。仅对 HY4-Flash MRV2 单 P 的 PCP16、EP16、DP1、TP1 生效。D 原有入口不变。
- C 扩展只处理至少 8192 项的普通列表，内容须全部为 int32 非负普通整数。其他情况交回 Core。每次只调用一次原池方法，轮转、扩容和设备视图仍由 Core 管理。临时 bytes 峰值约为每个 ID 4 字节。全程保留 GIL。
- 先核对每个进程的 native int32 first payload 记录和逐 token 正确性。缺少实际命中证据的档位不能计作开启。按相同模型、路由、绑核、预热、APC、并发和调度预算分别跑客户两个 P profile，报告平均及尾部 TTFT、单卡输入和未命中 TPM、排队、失败和抢占。另采 trace 检查早晚 rank 差值，不把 profiler 对照计入正式成绩。

## 12 月 17 日晚增量

在 0.33 的 int32 请求缓冲区局部使用分块拼接。借鉴 [vLLM d3f74133 的 UvaBufferPool 和 StagedWriteTensor](https://github.com/vllm-project/vllm/blob/d3f741338c4aecf9010b6a74943ee06736ad38cb/vllm/v1/worker/gpu/buffer_utils.py#L131-L134) 的分块设计。普通长列表在 stage_write 时通过本地 C 扩展转换为不可变的 int32 字节串，避免再次生成整个 Python 列表。混入特殊对象时恢复列表语义。最终合并后仍调用一次本地 Core 的 copy_to_uva。保留 Core 既有的设备写入、内存归属和复用时序。

基于新的 p_budget_r0_ef0832 和原有 4-wave INT8 配置，使用 Python 3.12 构建 overlay 至 variants/p_ch2_ef0832。HCU_HY4_FLASH_P_PACKED_IDS=chunks 为新开关，默认关闭。p4coff 对照 p4off，p4cmap 对照 p4map。以日志中 16 个进程各自的首次分块写入以及独立 trace 的首段时间为准，不能只查启动变量。

在 CPU 3.12.12 和 NumPy 2.2.6 下两次独立回放。四条 103680 输入合计从 10.80 和 10.31 ms 降到 1.24 和 1.07 ms，三条 306688 合计从 24.08 和 23.12 ms 降到 2.76 和 2.37 ms。每组 3 次预热及 15 次计时的后者中位数。每次验证全部元素。计时包含拼接、类型转换、普通 NumPy 内存拷贝和清空，不含实际 UVA、H2D 或 GPU，不能当成整机实测增幅。
