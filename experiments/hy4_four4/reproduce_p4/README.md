# HY4-Flash W4A8 超节点单 P 复现

这组实验在 gfx938、64 CU 的四张 HCU 上运行一个 vLLM 0.33 实例。TP1、PP1、DP1、PCP4、EP4 共用四张卡。只测 prefill 和首 token，保留 Mooncake producer 配置。两个桶分开测，输出固定为 1，无法据此计算稳态 TPOT 或完整 PD 的吞吐。

先用 `rpc` 复现对照。其他变体用于比较，不能直接把多处同时变更的收益归给单项优化。

| VARIANT | Token 传递与前缀 | BMM 覆盖表 | SWA |
|---|---|---|---|
| rpc | 紧凑 int32 传递和公共前缀复用 | Query + Value | 基准 |
| rpcvalue | 同 rpc | 仅 Value | 基准 |
| fastids | 增加连续数组路径 | 仅 Value | 热分支版本 |
| shkv | 增加 DSA 共享前缀路径 | 仅 Value | 基准 |

在 fastids 基础上可选以下 256K 单 P 实验。更换 VARIANT 时请新建 BUILD，保留干净的编译目录。

| VARIANT | 改动 | 核验要点 |
|---|---|---|
| dense29 | 为 Q-B 和共享专家两处投影选择分行 INT8 量化内核 | 预热时四个 rank 都应记录 1024、1536、3072 三个宽度的 `DENSE_V2_COMPILED_HIT` 并完成逐码和 scale 检查 |
| skip29 | 跳过纯稀疏预填充用不到的稠密 MHA 元数据 | 检查四个 rank 的 `HY4 P4 skip dense MHA metadata`。保留 FP8 元数据，短序列、混合批和需要掩码的路径回退 |
| fwht29 | 扩展 IndexPool 的 FWHT 单 warp 分派 | 对连续 BF16、128 列、新增 163376 至 163840 行且为 16 的倍数进行逐形状校验 |
| ihc29 | 改变 iHC 残差更新与下一层投影的 Triton 分块 | 仅 gfx938 64 CU，每卡 10218、10220、10222 行 |
| combo29 | 启用 skip29、fwht29、ihc29 | 先与 fastids 同并发比较，再与 skip29 比较以区分主机和设备的影响 |
| joint29 | 在 combo29 基础上启用 dense29 | 各 rank 分别核验三种宽度的量化结果 |
| peak29 | 在 joint29 基础上融合 attention 输出门控和量化，选用 H32 dsa_hot | 每个 rank 核验门控融合与 H32 内核。名称仅标记实验，不能据此判定最优 |
| swa30 | 在 peak29 基础上，复用同一次前向的 SWA 窗口索引映射 | 在四个 rank 分别查找 `HY4_SWA30_EXACT`，用单独的 trace 核验重映射调用次数 |
| gate30serial | 在 peak29 上让滑窗层先执行注意力，再在同一流计算门控投影 | 逐 rank 核对 `HY4_GATE30_HIT` 和 `serial`，核查主流与辅助流的 INT8 调用分布 |
| gate30equal | 在 peak29 上将滑窗门控投影的辅助流优先级从 -1 改为 0 | 逐 rank 核对 `HY4_GATE30_HIT` 和 `equal`，确认设备实际调度与耗时 |

两个门控实验互斥，只对 H64、窗口 512、每卡 1,024 到 10,240 行且启用了门控量化融合的滑窗层调整调度。保留原来的图捕获和短输入处理。H32 层沿用原策略。比较时使用同一组物理卡、多轮相同请求，分别核对模型输出、吞吐及延迟。两个流的累计耗时存在重叠，需结合整步耗时分析。回退选择 `peak29`。

`swa30` 只在完整窗口预填充、单段工作区、H64、窗口 512、设备与执行流一致时复用本次前向计算的偏移和长度。各层仍独立计算 KV 和注意力。首次复用时按设备、分段数和行数区间抽查两项整数张量，差异会中止执行。没有命中日志时不得归因于复用。开关只在该候选启用，回退使用 `peak29`。该版本供实验复现，精度验收和客户协议测试另行执行。

### 96 GB 四卡 256K C24 候选 fit24

按下文统一流程设置 `VARIANT=fit24`，构建、预检和启动使用同一个变体名。保持 mix89 的 40,800 token 调度预算、PCP4 EP4 和客户前缀缓存。增加跨层 iHC，关闭 producer 门控量化，使用 `data/qv_fit24.csv`。早期实验提交 `8c20c14` 的 fit24 在短问答检查中出现不同问题输出相同且截断，禁止用该提交交付。当前候选恢复 mix89 的注意力投影代码，需要重新做功能与精度验证。

新增的 iHC 行数为 9362、9363、9364、9367、9392 和 9408。这些是四卡分片后的实际行数，与客户端并发不同。BMM 表基于 mix89 追加 26 条 Value 和 36 条 Query。仅在 gfx938 64 CU 同软件栈上测试，属于可选实验。对照时分开编译缓存，先预热再按 C24 两轮各 240 条核对 PC 命中率、平均 TTFT（ms）、单卡输入和未命中 TPM，另做数值与精度回归。

### 96 GB 四卡高并发实验 combo34

使用 `VARIANT=combo34` 和 `ENGINE_FRACTION=0.910`。沿用 int24 的 BMM 和 INT8 调优表，扩展 iHC 的行数白名单，启用 BF16x3 路由候选。先核对路由实际调用，再做长短请求精度对照。该组合同时改变了显存预算和代码，不能用它单独归因。单 P 输出 1 token，C34 和 C36 分别单独预热后各测两轮，检查正式窗口未触发编译、无抢占及 PC 命中率一致性。此配置仅供实验。

### 对照 combo34 的 INT8 实验 combo_matched

同卡先后运行 `VARIANT=combo34` 和 `VARIANT=combo_matched`，两者均设 `ENGINE_FRACTION=0.896`。沿用相同的 BF16x3 路由、iHC、BMM 表及调度参数。唯一配置差异是后者使用下文 matched 的 INT8 表。分别用新缓存预热和复测，另采四卡 trace 核实 16,384 × N × 1,024 的实际调用。按 INT8 调用确定 N，不能用 BMM 的行数代替。微测的单算子收益不代表服务吞吐提升。

### 同卡对照 matched

对照组使用 `VARIANT=int24`，实验组使用 `VARIANT=matched`。两组使用相同的四张卡和
`ENGINE_FRACTION=0.896`，预算 40,800，保持原路由、iHC 和 BMM 配置。实验组仅为
输出宽度 16,384、输入宽度 1,024 的 INT8 GEMM 新增 10,206 到 10,214 之间的五个偶数行数。
使用 gfx938 64 CU 对应的 hipBLASLt 版本，按文末方法检查实际内核。该配置用于实验，收益待整机验证。

### 高并发 INT8 对照 t34

沿用 combo34 的启动参数和显存预算，设置 `VARIANT=t34`、`ENGINE_FRACTION=0.910`。仅改动 hipBLASLt 调优表。在 gfx938 64 CU、表头版本 4a0cab8a-dirty 上，为 M=16384、K=1024、N 为 10158、10164、10212 或 10214 的形状选择 27200。四组 LightOp 输出哈希与默认算法一致。每个尺寸单独保留版本和表头，替换运行库后需要重新验证。微测结果不能替代服务性能和精度验证。

### 96 GB 四卡 INT8 对照 int24

对照组用 `VARIANT=fit24`，实验组用 `VARIANT=int24`。请在干净的进程环境启动，并先清除父进程中的 `HIPBLASLT_TUNING_OVERRIDE_FILE`。后者从服务启动时指定 `data/int8_fit24.txt`，只适用于相同的 gfx938 64 CU 和 hipBLASLt 构建。文件里每条数据前都有版本行和表头。此版本将所有数据写在同一个表头下时，逐个抓取内核发现只有第一条生效。LightOp 的 NT 接口在调用底层 TN 时会交换操作数，表中 N 对应每卡行数。

独立测试在 9,392 和 9,408 行各校验四个尺寸，核对默认和选优两种路径的内核与输出。服务端仍须独立检查长短输入、模型精度、预热后的延迟与吞吐。单算子结果无法代替整机测试。

### 96 GB 四卡异步调度实验 ep4async

构建和启动都设 `VARIANT=ep4async`。该版本使用独立的 20 个调度槽、40,800 个全局调度 token、PCP4 EP4、主存分片和异步调度器。使用原有静态专家表，关闭 DSA 共享页。四卡在同一 NUMA 节点上，运行时将主存优先分配在对应节点。98,288 MiB 每卡实测使用 `--engine-fraction 0.896 --precompile`。检查 launch.json 中 HY4_ASYNC37=1、HY4PackedSchedulerAsync、两个 40800 参数、value_async.csv 路径及哈希。预编译使用 warm52.py，预期 112 个键，结果仍写在 precompile29.json。

和 ep4host 对照时重新构建、使用独立缓存。预热覆盖两组 240 条不同请求和目标并发下 80 条请求。若计时窗口出现新编译、抢占或两轮波动超限，保留原始数据并用新请求重新确认。各实例的图捕获应在计时前完成。256K C34 为内部扩展并发，模型精度和 1M 需另行验证。

### 96 GB 四卡调优候选 mix81 和 mix89

两者沿用 ep4asyncshare 的环境和 0.896 的显存比例，开启 ROUTE28 和 HY4_LINEAR_CHUNKS。构建与启动时使用相同的 VARIANT，每次使用独立目录和新进程。mix81 在 value_async.csv 基础上增加 23 个 Query BMM 配置。mix89 另替换 8 个 H64 Value BMM 配置。两张表针对 gfx938 64 CU 的原始张量布局和测试软件栈，换硬件或算子版本后需重新验证。表项已通过独立算子验证，整机收益和完整精度待验证。不要用 ep4asyncshare 的成绩代替这两个候选的成绩。

### 96 GB 异步调度加 DSA 共享前缀实验 ep4asyncshare

使用 `VARIANT=ep4asyncshare` 和上面异步方案的相同预算。四个 rank 均应有 `HY4_DSA_SHARED exact`，检查共享页计划中的实际行数。这个版本保留了可选的路由及 RPC 代码，测量时未开启 HCU_HY4_FLASH_ROUTE28、HY4_LINEAR_CHUNKS 或 HCU_HY4_FLASH_RPC_PAIR，无须导入可选的 _hy4_rpc_pair 二进制扩展。仅在独立采集 trace 时创建 `$BUILD/run/cc/trace_slots.enabled`，记录 DSA_BARRIER71 和调度槽位。采集后移除该标记。

### 96 GB 四卡共享前缀实验 ep4share

构建、启动时均选 `VARIANT=ep4share`，使用全新 BUILD 和运行目录。这个变体在 `ep4host` 上增加 DSA 物理前缀页去重。保留 EP4 主存分片、RPC 数组、Value BMM 表、H32 dsa_wait4 和 SWA swa_hot。早期的 `shkv` 使用不同的基线。对照时将 VARIANT 改回 `ep4host` 并重新构建。

在 98,288 MiB 的 gfx938 上使用 `--engine-fraction 0.89 --precompile`。核对 launch.json 中 HCU_HY4_FLASH_DSA_SHARED_PREFIX 和 HCU_HY4_FLASH_EP4_PINNED_ENGRAM 都为 1。对四个 worker 分别检查 `HY4_DSA_SHARED plan` 中的 raw、shared、packed 和 `HY4_DSA_SHARED exact`。只合并同一步同一层中物理页号相同的完整前缀页。遇到 `skipped` 表示该次采用原路径，不能据此推断其余请求均命中。两轮独立预热后检查正式轮次的编译和抢占记录。短答及长输入冒烟测试不能替代完整精度验证。

### 四卡主存查表实验 ep4host 和 gate30host

`gate30host` 在 `gate30equal` 上仅替换两份 Engram 源文件，激活 EP4 主存分片。此版本保留 H32 的 dsa_hot 和 SWA 同优先级调度。与 `ep4host` 比较时要区分这两项差异。请在四个 rank 核查映射页、CPU 内存策略及门控实际命中，再做长输入验证。

在报告 98,288 MiB 的 gfx938 卡上，四卡单 P 已用 `ep4host` 和 `--engine-fraction 0.89` 跑通两档长输入。保持 TP1、PCP4、EP4、每步 40,832 token、最多 16 条序列、FP8 KV 和前缀缓存。该比例控制引擎预算，加载和编译时仍可能分配额外显存。较高的 0.91 预算在稳态出现过 HIP 分配失败重试。复测时按客户端计时窗口检查各 rank 分配告警，并单独保留预热日志。

构建前设 `VARIANT=ep4host`。第 4 节的两条命令会传入引擎预算，启动时额外传入 `--precompile`。主存绑定应按实际卡和 NUMA 拓扑选择。单实例测试使用映射到同一 NUMA 节点的四卡。多实例部署前核对驱动允许注册的主存总量，机器空闲内存不能直接当作可注册容量。

在 joint29 基础上，EP4 各 rank 继续拥有四个相邻哈希头，只把本地 BF16 表放入页锁定主存。GPU 通过 UVA 读取，保留原有 EP 通信。需使用具有足够可锁页主存的独立实例。单实例四个 rank 的表合计约 118 GiB，测试环境另观察到 16 个 8 GiB 的主存驻留分配。核对 NUMA 亲和、GPU 及主存峰值、前缀命中、抢占和精度。

将下文构建与启动的 VARIANT 设为 ep4host，启动和配置检查均需显式传入引擎预算。在单卡显存 147440 MiB 的原环境，附加参数 `--engine-fraction 0.60663375 --precompile` 可将引擎预算限制为约 87.35 GiB。该比例不能直接照搬到显存为 98288 MiB 的卡上。相同预算在后者上对应 0.91。不要同时开启通用 Engram CPU offload 或 shared 模式。

复测联合方案时，在构建和启动时选择同一个 VARIANT。启动命令附加 `--precompile` 可在独立 CPU 子进程向本次运行的 Triton 缓存预编译 IndexPool 和 iHC 尾部形状。需要 gfx938 的 HCU Triton 3.7.0 环境。核对 `precompile29.json` 的 complete、cuda_initialized 和键数，联合方案预期 91 个键。仍需分别预热真实请求并检查计时区间内有无新增编译。

这些变体只在明确选择时启用。逐位校验、冒烟与正式精度验收分别记录。比较同一数据集两轮的实际输入、未命中输入、TTFT 和抢占，不能用单算子收益推算整机成绩。

可在空闲的单张 gfx938 上复核 FWHT 与 iHC。先执行第 1 节设置 T，令 DEVICE 为分配的本机空闲卡号。微测只使用合成输入，单独保存原始计时，避免与服务压测同时占用同一张卡。

```bash
out=$(mktemp -d)
python3 -B "$T/prepare.py" "$out/ref" --source-only --variant fastids
HIP_VISIBLE_DEVICES="$DEVICE" python3 -B "$T/triton/fwht29.py" "$out/ref" "$out/fwht.json"
HIP_VISIBLE_DEVICES="$DEVICE" python3 -B "$T/triton/verify_ihc29.py" "$out/ref" "$out/ihc.json" --device cuda
```

检查两个 JSON 都有 `complete=true`。FWHT 需核对输出与 scale 的逐字节一致性和缓冲区哨兵。iHC 仅选用 post 路径的 m32n16w4，核对该配置的误差、哨兵及图回放。元数据裁剪的适用范围见 [skip29 检查](skip_meta/README.md)。

共同设置见 [service.json](service.json)。每步全实例 token 预算 40,832，最多 16 条活跃序列。每个 rank 实际行数还取决于缓存、切分和填充。FP8 KV、BF16 prefill、MegaMoE、固定专家映射、MQA 编码、TopK、iHC、Query 工作区和输出拷贝优化均随本目录复现。DSA 默认用 H32 wait4。保持启动环境干净，特别是不要强制设置解码内核。

## 1. 检出和离线核验

```bash
git clone --branch proj_033_hy4_flash_w4a8_supernode --single-branch \
    https://github.com/cumtchw/vllm-plugin-das.git
cd vllm-plugin-das
git rev-parse HEAD
export T="$PWD/experiments/hy4_four4/reproduce_p4"
bash "$T/check_cpu.sh"
```

保留输出的提交号，复测同一版用 `git checkout --detach <提交号>`。离线检查会生成各变体的独立源码、五个 Attention 候选源码，并运行 MQA、TopK 和路由测试。只检出代码不会改变当前服务。已有 Python 测试依赖时，可在仓库根目录补跑 13 个适配回归文件。

```bash
mapfile -t tests < "$T/cpu-tests.txt"
PYTHONPATH="$PWD/adapter_extension/src" python3 -B -m pytest -q -o addopts= -p no:cacheprovider "${tests[@]}"
```

## 2. 准备可复测的服务环境

使用独立的 DTK 26.10 容器、CPython 3.12、Torch 2.13、对应 DTK 版 vLLM、HCU Adapter、LightOp、FlashMLA、DeepGEMM、Triton、Mooncake RDMA 与可用的网络接口。并行分词使用 tokenizers 0.23.3 和 transformers 5.20.2。具体包版本和框架文件指纹见 [check_env.py](base/check_env.py)。原始 wheel、模型权重、客户套件、数据和运行日志需另行准备。脚本不会下载这些文件。

1. 按 [基线环境说明](base/README.md) 核对 vLLM 的 [PCP 全局写入补丁](../../hy4_flash_pcp_20261209/core033_pcp_global_write.patch)、HCU Adapter 的 [运行时元数据补丁](../../hy4_flash_share_20261212/adapter_runtime_metadata.patch) 与 [FlashMLA 接口适配](base/adapter_flashmla_optional_abi.patch)。在干净的测试容器中按需应用，已匹配的文件无需重复打补丁。
2. 在容器内运行 `python3 -B "$T/base/check_env.py"`。出现不一致时先查清版本及路径。构建还需 C 编译器、Python 开发头和 PATH 中的 aicc。
3. 准备本地授权源码。DeepGEMM 仓库需包含 `00880bd30d2a78ea94ca0ce9c8b799e917475eb0`，LightOp 仓库需包含 `911fcd600023a7f440af68d8173c266448548df4`，FlashMLA 工作树使用 `52f346b143c6551104103692197f968a1948b764`。外部源码不随本目录发布。
4. 准备所用 W4A8 模型和客户 tokenizer。启动脚本检查 config、tokenizer 和模板文件的 SHA256。权重分片须另核对模型版本。启动参数允许加载模型代码，仅使用可信本地模型。

## 3. 编译和单卡校验

在服务容器中设置实际路径。BUILD 必须是仓库外尚不存在的目录，DEVICE 指一张已分配的空闲卡。脚本在子进程中限定可见设备，不会启动模型服务或替换已安装的包。

```bash
export DG=/path/to/deepgemm-das
export LIGHTOP_ROOT=/path/to/lightop
export FLASHMLA_SRC=/path/to/flashmla
export MODEL=/path/to/hy4-flash-w4a8
export TOKENIZER=/path/to/customer-tokenizer
export VARIANT="${VARIANT:-rpc}" DEVICE=0
export BUILD="$(mktemp -d)/build"
bash "$T/build.sh"
```

[构建脚本](build.sh) 依次准备插件和原生 Token ID 扩展、[MLS](mls/README.md)、[DSA 与 SWA](resident/README.md)、[MQA](mqa/README.md)、[TopK](topk/README.md)。MLS 与 resident 固定 HIP 编译单元 ID，避免绝对路径改变生成文件。MQA 和 TopK 编译后要通过单卡对照，随后把实际库指纹写入新的插件副本。最终入口是 `$BUILD/topk/src`。保留构建目录及校验 JSON。若中途失败，保留日志并使用新 BUILD 重试。

## 4. 启动四卡实例

使用 Bash，将 DEVICES、IFACE 和 NODE_IP 改成本机实际分配的四卡及 RDMA 网口。选择四个连续空闲端口。默认 HTTP 仅监听本机。每个并行实例须使用互不相交的设备、端口和独立目录。

```bash
export DEVICES=0,1,2,3
export IFACE=rdma_interface_name
export NODE_IP=local_interface_ip
export PORT=29420
args=(--variant "$VARIANT" --src "$BUILD/topk/src" --model "$MODEL" --tokenizer "$TOKENIZER"
      --resident "$BUILD/resident" --resident-results "$BUILD/resident.json"
      --mls "$BUILD/mls/libhy4_mls_template.so" --mqa "$BUILD/mqa"
      --devices "$DEVICES" --interface "$IFACE" --address "$NODE_IP" --port "$PORT")
start_opts=()
if [[ "$VARIANT" == ep4async || "$VARIANT" == ep4asyncshare || "$VARIANT" == mix81 || "$VARIANT" == mix89 || "$VARIANT" == fit24 || "$VARIANT" == int24 || "$VARIANT" == combo34 || "$VARIANT" == t34 || "$VARIANT" == matched || "$VARIANT" == combo_matched ]]; then
    args+=(--engine-fraction "${ENGINE_FRACTION:-0.896}")
    start_opts+=(--precompile)
elif [[ "$VARIANT" == ep4host || "$VARIANT" == ep4share || "$VARIANT" == gate30host ]]; then
    # 98,288 MiB/card. Adjust for other device capacities.
    args+=(--engine-fraction "${ENGINE_FRACTION:-0.89}")
    start_opts+=(--precompile)
fi
python3 -B "$T/serve.py" "${args[@]}" --run "$BUILD/check"
python3 -B -u "$T/serve.py" "${args[@]}" --run "$BUILD/run" "${start_opts[@]}" --start >"$BUILD/server.log" 2>&1
```

第一条命令生成 `check/launch.json`，逐项检查路径、源码、库、资格记录、BMM 表和静态专家映射。第二条命令前台运行。使用另一个终端检查 `curl -fsS "http://127.0.0.1:$PORT/health"`，确认四个 rank 的拓扑、内核启用日志、无回退和无异常。停止时在服务终端按 Ctrl+C。回退时用先前的 BUILD、对应 VARIANT 和新运行目录。

要独立验证不同的 H32 分支，在两条启动命令都加 `--dsa-hot`。要评估 Top16 路由，按 [路由候选说明](routing/README.md) 在完整单卡校验后另建目录，显式使用生成的启动器和 `--route28`。两项均为候选。单卡验证不代表模型精度或整机收益。

## 5. 客户端、复算和可比较范围

使用单独的 vLLM 0.24.0 客户端环境，按 [完整客户端步骤](client/CLIENT.md) 生成或核验输入，分别运行 1M C6、256K C24/C30。服务端编译缓存目录为 `$BUILD/run/cc`，需在客户端可读。C 表示客户端并发。256K 的 24 和 30 为扩展档，不能用于替代客户原始协议验收。桶名沿用套件场景，实测请求长度以生成文件和客户端记录为准，不能把桶名当成单次调度 token 数。

- 独立预热并确认编译、调优、图捕获已稳定。每桶另跑 80 条预热，各并发两轮。单独保留预热、失败、抢占、命中和编译变化，跳过不稳定数据的性能比较。
- 结果按四卡折算。联合达成率取输入和未命中输入两项达成率的较小值。带 profiler 的数据只用于归因。多实例并行筛选后还须独占复核并完成模型精度验收。
- 保存提交号、容器版本、运行目录、客户端原始记录和服务日志。原始日志留在受控环境。分析入口包括 [逐流算子拆解](breakdown.py)、[主机与设备间隔](host_gaps.py) 和 [BMM 覆盖核验](verify_bmm.py)。

### 核验 INT8 GEMM 的实际行数

开启 record_shapes 后，单独采集四个 rank 的 trace。用下面的命令检查 40,800 token 的完整预填充 step。

```bash
python3 audit_int8.py --budget 40800 --output int8.json "$TRACE_DIR"/*rank*.gz
```

脚本通过 External id 关联 LightOp 与 GPU 内核。按输入张量的行数统计，区分主流和辅助流，
保留每次实际选用的内核名。汇总值为每卡每步的内核累计时长，两条流之间可能重叠。
如果没有匹配预算的完整 step、四卡窗口不一致或者 CPU 算子归属不明确，检查会失败。

### 对齐分配告警与计时区间

在同一台机器、同一次开机和相同时区运行，客户端和服务端需使用同一系统时钟。
每次只传入同一年度内该服务处理的正式轮次，避免混入预热或其他服务的日志。

```bash
python3 audit_alloc.py "$SERVER_LOG" "$RUN_DIR"/c34_r?.json --output allocation.json
```

检查结果包含计时区间内 HIP 分配器的告警次数、设备号、申请大小及首词返回间隔。
同一轮若多卡同时触发分配告警，会分别计数。告警与请求失败、抢占分别统计。
跨重启回放时可通过 `--offset` 提供原运行时记录的时钟偏移。估算的轮次结束时间与客户端时间戳相差超过两秒会报错。

### 跨 step 的通信等待与 HIP 分配告警

在同一节点抓取有连续满预算 step 的四份 trace，保留同一服务的时间戳日志。示例命令如下。

```bash
python3 -B audit_stalls.py "$SERVER_LOG" "$TRACE_DIR"/*rank*.gz --year 2026 --budget 40800 --out stalls.json
```

脚本按主流相邻标记之间的间隔裁剪事件。每行按 rank 给出间隔、无设备活动、主机 hipFree、设备通信四项时间，单位均为 ms。告警用设备、线程、字节数及 hipMalloc 结束时间前后 2 ms 联合匹配。需同机同年、日志使用主机本地时区、进程主线程发起分配且设备序号与 rank 对应。跨流或跨 rank 的重叠时间不能累加。告警和停顿同现不能直接推出正式吞吐收益，需在相同设备上单独调整显存预算并复测。

### iHC 输出头 FP32 投影内存预检

在 gfx938 容器内指定一张空闲卡运行。此脚本只测 BF16 激活从 4 × 3072 展平转为 FP32 后与 4 × 12288 权重的投影。按行分块可能改变矩阵库的算法选择，逐比特对比不通过时不得认定等价。此处没有加载服务权重，也没有覆盖完整 iHC 的归一化和门控。服务默认行为不变。

```bash
HIP_VISIBLE_DEVICES="$FREE_DEVICE" OMP_NUM_THREADS=1 python3 -Bu probe_head_chunks.py > head_chunks.jsonl
```

### 检查 iHC 对行数的重复编译

在独立 gfx938 设备上运行，使用新建缓存目录。SRC 指向 prepare.py 生成的 combo34 或 t34 源码根目录。

```bash
TRITON_CACHE_DIR="$(mktemp -d)" HIP_VISIBLE_DEVICES="$GPU" python3 -B probe_ihc_rows.py \
  "$SRC/hcu_vllm_das/models/hy_v4_flash/ihc_pre_norm_gfx938.py" --gpu
```

去掉 --gpu 只检查源码哈希和两组 Python 源码的语法。GPU 模式对 11 种行数验证两个 stage1 内核，保持分块参数一致，比较输出字节、末行保护区与 Triton 编译键数量。该实验不修改服务端的代码或缓存，不能用来推算端到端吞吐。
