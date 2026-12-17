# HY4-Flash W4A8 单 P 的 16 卡对照

这里准备单进程组 TP1、DP1、PCP16、EP16 的上机对照。保持 Engram EP16、NUMA 就近绑核、并行分词、同步调度、Piecewise Graph、MegaMoE 和客户原版 pdbench 不变。P 端最多输出 1 token。每个 profile 单独冷起并独立预热，profile 与计分分开。只做了离线测试。

| 入口 | 每步 token 上限 | max_num_seqs | 每卡 T_max |
|---|---:|---:|---:|
| pmlsencode | 40960 | 1024 | 4608 |
| p41q256 | 40960 | 256 | 3072 |
| p65q256 | 65536 | 256 | 4608 |

每步的 batched 与 scheduled 预算相同。PCP 以每个请求最多两行额外空间估计上界，再按工作区要求对齐。T_max 只表示预留容量。原来触发 0x29 的服务没有可用的吞吐测量值。不要把 65536 搭配 1024 个序列，最坏需要每卡 6144 行，超出本轮范围。

固定 40960 比较前两行，检查缩减序列上限和工作区对小批次的影响。固定 256 个序列比较后两行，检查放大调度预算能否减少长后缀切块，以及较大工作区带来的代价。第二组比较中 token 上限和工作区一起变化，应同步记录每步真实行数、请求数、调度开销、KV 占用和抢占。服务的序列上限与客户端并发分别记录。

## 离线复现

在本目录执行，CAP 为历史采样目录，SIM 为仿真归档下的 prepare 目录，S 为其父目录。使用两个空输出目录，LAB 需预先放置校验过的 variants/p_n1_ef0832 和 mls_stage。B 为插件仓库的绝对路径，A 为本目录的父目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B overlap.py "$CAP" "$SIM/measured/HY4_P_MegaMoE_rank.csv" "$REVIEW"
python3 -B load_effect.py "$S/routes" "$SIM/measured" "$REVIEW"
python3 -B prepare.py "$LAB" "$B"
HY4_LAB="$LAB" HY4_ARCHIVE="$S" PYTHONPATH="$A:$LAB/variants/p_budget_ef0832/adapter_extension/src" python3 -B -m unittest test_budget
```

prepare 拒绝覆盖已有候选。测试核对历史命令、文件摘要、控制开关和故障日志拒绝路径，不会访问设备。旧包 g1b0abc 的结果和对照边界见 MEGAMOE.txt。判定采用 P 平均 TTFT 严格小于 7000 ms，按 16 张卡同时核对两种输入 TPM。客户自检未全部通过的记录仅作内部定位。

## 上机顺序

先在独占时段按 ../mls16/README.md 隔离检查 ef0832 的工作区、数值、边界和多次复用。遇到 0x29 保留现场，停止后续设备测试。设备单测通过后再用 run_candidate.py 显式选择入口和桶，检查 16 个 rank 的容量日志、NUMA 位置及实际参数。先跑 40960 对照，再测 65536。保留启动失败、超时和自检失败记录。新增入口不会自动启动或更改当前服务。

## 分离 EPLB 影响

在同一 LAB 内继续执行，R0 的五个文件取自已测试的 51a1d84。两个替换文件在该提交的父版本必须与预算对照完全一致。使用 16 卡原始校准计数重建两桶映射，检查 SHA256、每层 512 个专家的反向置换，以及调换两个桶时拒绝启动的行为。

```bash
python3 -B placement.py "$LAB" "$B"
HY4_LAB="$LAB" HY4_ARCHIVE="$S" PYTHONPATH="$A:$LAB/variants/p_budget_r0_ef0832/adapter_extension/src" python3 -B -m unittest test_budget test_placement
```

| 固定的调度预算 | 对照 | 应用 R0 | 共同插件 |
|---|---|---|---|
| 40960 / 256 | p41off | p41map | p_budget_r0_ef0832 |
| 65536 / 256 | p65off | p65map | p_budget_r0_ef0832 |

同一行的两个入口使用同一份代码和同一 P 端控制参数。开启的一侧指定历史校准得到的物理映射，关闭的一侧维持线性归属。每卡仍为 32 个物理专家。只使用对应桶的单 P 校准结果，拒绝动态 EPLB、冗余专家及不同哈希的映射。以 1M、40960 的两档为优先对照。检查上机日志的真实调用，随后比较 65536。不可将离线重建的校准文件当作重新上机采集的数据。完整模型精度、设备上的实际路由和吞吐尚未验证。

## 专家选择与稳定性复核

```bash
python3 -B routing_cost.py "$CAP" "$REVIEW"
python3 -B stability.py "$SIM/measured" "$REVIEW/stability.csv"
TRITON_INTERPRET=1 MODEL="$MODEL" python3 -B -m unittest -v test_gate_topk
python3 -B gate_probe.py
```

从 6 组旧包的 96 份 trace 中按 worker 线程的 HIP 提交顺序找出路由、物理编号转换和 MegaMoE。每步、每卡核对 41 个位置及 TopK 网格与补齐后行数。routing.csv 给出各卡每步累计的均值和最大值，单位为毫秒。1M 开启重排时，每卡每步平均耗时如下。

| 设备工作 | 每步累计 | 相对平均采样步长 1101.77 ms |
|---|---:|---:|
| MegaMoE 主核 | 168.94 ms | 15.33% |
| 原生 gatherTopK | 28.50 ms | 2.59% |
| 重排新增的 4 个编号转换算子 | 1.31 ms | 0.12% |

设备时长不能直接当作可节省的端到端时长。共 19680 次同卡调用中有 12 次的 MegaMoE 开始时间早于同一流中前一个算子的结束时间超过 1 微秒。最大异常 193.397 微秒出现在 256K 绑核组。记录按提交顺序保留在表中，见 overlap_gt_1us 和 max_overlap_us。不可将这些异常解释为可利用的流并行。1M 开启重排组共 3280 次，2 次有这种情况，最大 9.9 微秒。

gate_topk.py 只替换对已经加过偏置的 512 个 FP32 分数选 16 个专家的操作。先确定第 16 大值，再用一次前缀和同时统计严格大于阈值和等于阈值的编号，各自按原列顺序写入。调用方仍用未加偏置的分数取权重。未注册到推理服务。相同分数或并发写出可能改变编号顺序，参见 [PyTorch v2.13.0 的 ROCm 实现](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/cuda/TensorTopK.cu#L168-L211)。该实现仅供参考，不能代替 DTK 实际对照。

CPU 检查采用 PyTorch 2.13.0+cpu 和 Triton 3.6.0 解释器。41 层真实门控权重，每层 4 行合成激活，以及并列、全同、负数、非有限值和随机测试。检查确定性参考顺序、取值集合及无边界并列时的专家集合。CPU 结果不保证 HCU 上的编号顺序、权重或最终模型输出相同。公开的 Triton 3.6.0 不识别 gfx938。已在 126 自用容器中用 DTK Triton 3.7.0+dtk2610.torch2130.2611251948.g0d7c9c 离线编译 gfx938 下 1、2、4、8 warps 四种配置。未调用设备内核。

有独占机时后，在 127 自用容器中选一张空闲卡，单独执行以下诊断。保留上级 mls16/flash_ref.py 的相对目录关系。使用真实门控权重构造合成分数，计时不含数据构造。只比较选择专家编号这一步。Graph 预热后计时 7 组，每组 50 次，样本和错误均保留。出现编号、顺序、重算权重差异或对照自身不可复现时，不将候选用于推理。通过后仍须走完整模型验证。

```bash
HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -Bu gate_probe.py --device --model "$MODEL" > "$OUT/gate_device.jsonl" 2> "$OUT/gate_device.err"
```

## 客户自检 C9

stability.csv 从客户原始 result.json 的每档 repeat 读取全精度 QPM、平均 TTFT。复算每项的极差除以两轮均值，与原始 C9 逐组核对。按本地客户工具 337739c 的 pdbench-1.0 设置，单档两者最大值超过 1% 提示，超过 3% 失败。保留原结果，不剔除首次请求、不改变客户的预热数或计分规则。

- 1M 开启重排的 trial_pmapencode_1m_p 只有并发 1 超过 3%，TTFT 波动 7.15%。两轮服务端窗口的前缀命中率分别 92.764%、94.858%，未命中占比前者较后者多约 40.7%。
- 256K 就近绑核的 segment_pn1encode_256k_p 在并发 1、4、5、7 超限。并发 1 的 TTFT 波动 28.53%，两轮未命中占比相差约 51.7%。并发 4 和 5 前缀命中率分别相差不到 0.004 个百分点，平均 TTFT 波动仍有 13.70% 和 10.77%。
- 每轮 80 条正式请求，服务端窗口统计到 90 条，包含预热。命中率差异不能单独解释客户端计时。下一步独立记录预热结束前后缓存计数，以及正式期间每步新增 token、实际批次、编译和 rank 到达时差。若做清空前缀的实验，单独归档，不替换正式成绩。

运行 `python3 -B report.py "$REVIEW" "$OUT/HY4-Flash_P16_EPLB_C9.xlsx"` 生成四页内部复核表。依赖 Python 3.10 或更高版本和 openpyxl。输出路径须为新文件。
