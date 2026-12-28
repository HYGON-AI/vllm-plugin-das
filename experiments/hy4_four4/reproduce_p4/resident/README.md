# HY4 Flash DSA H32 与 SWA H64 的 resident 微测

本目录提供三个增量实验和各自的基线。脚本在独立目录生成源码并校验 SHA256，不会覆盖安装包、模型或服务。所有输入用固定种子生成。输出、LSE、最大值和缓冲区哨兵都通过后才做计时。

## 先决条件

- 插件基线使用仓库中已有的 `experiments/hy4_four4/resume22/native_sources/h32_strided`，两份源文件在提交 `4e66e6daf55efc81873cc545ed4e69ece5de4a77` 中已齐备。也可用 `--base` 指定含相同 `candidate.h` 和 `native.hip` 的目录。脚本会还原原来的 K512 对照组，并为五组输入或输出源码逐一验哈希。
- 编译需要另行准备获授权的 FlashMLA 源码，提交 `52f346b143c6551104103692197f968a1948b764`。只从 `csrc/gfx93/prefill/sparse/dsa_mls/legacy/include` 引用头文件。Git 工作树会检查版本和头文件目录的已跟踪改动。源码包须自行确认版本。两种形式都检查 `flash.h` 和 `intrinsic_mls_ds.h` 的哈希。预编译 wheel 无法替代这些头文件。
- 原实验使用 Python 3.12、DTK 26.10 的 `aicc`、PyTorch 2.13.0 及单张 gfx938 64CU。只生成源码不需要编译器或设备。不要用 `python -O` 跳过检查。

## 运行

从插件仓库根目录运行。将 `TOOLS` 设为本说明所在的目录，将 `FLASHMLA_SRC` 设为外部源码目录，`DEVICE` 为分配给微测的一张空闲卡编号。使用新的临时目录，避免把生成的第三方依赖产物或本机日志提交到仓库。

```bash
set -eu
WORK=$(mktemp -d)
python3 -B "$TOOLS/build.py" "$WORK/preview"
python3 -B "$TOOLS/build.py" "$WORK/kernels" --compile --flashmla "$FLASHMLA_SRC" --aicc "$(command -v aicc)"
HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1 python3 -B "$TOOLS/bench.py" "$WORK/kernels" "$WORK/results.json" --rows 5455 10208 --repeat 12 --loops 2
```

- 每个目录下的 `build.json` 记录源文件和实际生成的共享库 SHA256。不要跨环境直接复用旧库的哈希。变更编译器或架构后，需重新核查实际反汇编和边界条件。
- `bench.py` 可指定 `--heads 32` 或 `--heads 64` 单独测试。先检查边界输入和变输入的逐位一致性，另做三轮预热。每轮交替顺序，使用设备事件计时。`results.json` 中的 `live` 为本次重编的同头数基线。记录原始耗时和中位数，单次单位为 ms。结果必须有 `complete=true`。
- 仅验证合成的单算子输入。正式采用前仍需四个 rank 的真实 shape 和服务精度验证，正式吞吐另用业务客户端测试。

## 实验差异

| 组别 | 形状和修改 | 复核重点 |
| --- | --- | --- |
| `dsa_base` → `dsa_wait4` | H32、D576、K2048，首个 vmcnt 从 2 改为 4 | 在同一 wave 的同类 VMEM 请求按发起顺序完成的前提下，前五对 K 分片先读，后四对只能在 vmcnt(0) 与屏障之后读。H64 对照分支保留旧值。 |
| `dsa_wait4` → `dsa_hot` | H32、D576、K2048，保留 wait4 调度并调整两个重缩放分支提示 | 该独立入口仅接受 32 头，不用于 64 头。 |
| `swa_base` → `swa_hot` | H64、D576、K512，合并相邻 K 分片的 wave 地址选择，调整重缩放分支概率提示 | 每个 wave 的读取顺序保持，vmcnt(2)、后续全等待与屏障均保留。复核 m0 和立即数的 LDS 偏移，确认没有加载到相邻片段。 |

原实验中 `dsa_wait4`只改变了 H32 的 14 个等待立即数，`swa_hot` 在 H64 保持了 54 个静态屏障和 952 个静态 MMAC 指令。内核使用针对 gfx938 的内联汇编，编译器可能提示 m0 是保留寄存器，应核查构建日志与生成指令。位级对照只能确认测试覆盖范围内的行为。

## H64 和 H32 按头连续写入与 Value 投影

该微测对比同一组 `swa_hot` 和 `dsa_hot` 的两种输出布局。原布局按 token 连续，候选布局在同一个头内按 token 连续。两者输出的逻辑形状都是 [N,H,512]。分段计算时，跨头步长始终取完整张量的 N×512。候选不增加中间转置或拷贝。矩阵乘使用宽 256 的 Value 权重视图，跨头步长为 229376。

沿用上方的环境和已编译的基线。在插件仓库根目录执行，提前设置同一张空闲卡和 FlashMLA 源码路径。专用表只服务于原始 gfx938 64CU 环境。脚本核验两套库和表的哈希，其他环境需要重新验证。

```bash
python3 -B "$TOOLS/build_headmajor.py" "$WORK/head" --flashmla "$FLASHMLA_SRC" --aicc "$(command -v aicc)"
HIP_VISIBLE_DEVICES="$DEVICE" OMP_NUM_THREADS=1 ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH="$(realpath "$TOOLS/../data/head.csv")" python3 -B "$TOOLS/bench_headmajor.py" "$WORK/head.json" "$WORK/kernels" "$WORK/head"
```

检查 `complete` 以及各组 `exact` 和 `guard`。两个 67 行的边界用例不计时。其余 14 组各用两种输入验证注意力结果、最大值、LSE、投影和哨兵，再做四轮预热，九轮随机顺序的配对测量，每次连续三次求均值。查看 `combined` 评估布局对整段计算的影响，`attention` 只包含注意力。这里使用合成输入和设备事件，不能替代真实客户端吞吐或精度验收。
