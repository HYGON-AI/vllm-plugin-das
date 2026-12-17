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
