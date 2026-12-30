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
bash god8native30.sh valid_native --tp 1 --dp 8 --ep --dp8-engram --devices 8,9,10,11,12,13,14,15 --port 33640 --budget 128 --seqs 8 --stripe-new --draft-sample greedy --drafts 5
opts4=(--tp 4 --dp 1 --budget 512 --fraction 0.84 --draft-sample greedy --seqs 8)
bash goar6q.sh valid_ar6 "${opts4[@]}" --devices 0,1,2,3 --port 33650 --drafts 5
```

通过预检后换用新实验编号并追加 --start。分别配对 epq256_replay_big.py、ar6q_replay_big.py。主测试使用原客户端及两轮计时，记录同一容器镜像、真实卡数和已预填数据指纹。

* EP8 启用 native LL 优化，对齐激活和量化参照。保留逐层精度检查与 DeepEP 回退。8 个 rank 应各自核实 41 层的后端选择及映射、分片校验。
* TP4 每轮 5 个草稿加 1 个待验证 token。结合四卡图回放的消息尺寸，给 M 为 6、18、36 的 1536 和 3072 列激活加入 AITER AllReduce。检查每个 rank 的 captured AITER AR 日志。通信重排可能引入 BF16 舍入差异，单算子误差通过仍需模型精度验证。
* 初始 TP4 和本次 TP4 的最大上下文及并发上限不同。需要归因时在同样的 262144 长度、8 个序列和设备上做单变量测试。

汇总时将每个含 audit.json、trial.json 和 timed/d_only 的实验目录作为参数传给 decode_summary.py。检查未通过的记录只用于排查。独占验收必须按完整客户端协议重新运行。

```bash
python3 -B "$TOOLS/decode_summary.py" results.md t4ref6_256k_1 d8native30_256k_1
```

## 同一组八卡上的大并发对比

本轮固定 DFly5。256K 的输入和输出分别为 103680、848，1M 为 306688、524。两档分别设置合成接受率 69.15% 和 60.84%。合成验证结果仅用于选型。每个方案先检查并发升高时有效输出、实际运行数、等待数、抢占和缓存命中。最终以客户脚本的连续达标档和单卡输出 TPM 评估。

本地实验需要前文生成的 d8verified 目录和 god8native30.sh、epq256_candidate.py、epq1m_candidate.py、epq256_replay_big.py。将外部提供的 H16 代码放到上级目录的 peer30/s7/ep8pack46/adapter_extension/src/hcu_vllm_das/models/hy_v4_flash 下，算子放到 peer30/s7full/mqa19/index19.so。将本地获准使用的 D80 绑定器 bind80.py、roc80.py、roc.cpp 和 probe.py 放到上级目录的 tune80。把 probe.py 的权重路径改为实际检查点，另存为 probe127.py。下列指令需在匹配的 gfx938 推理环境内执行，每个探测进程只分配一张空闲卡。每次换运行时或权重都需重新选优。

```bash
(
  cd ../tune80
  c++ -shared -fPIC -O3 -std=c++17 roc.cpp -I/opt/dtk/include -L/opt/dtk/lib -lrocblas -o roc.so
  for m in 6 12 18 24 36 48
  do
    PYTHONPATH="$PWD" python3 -B "$TOOLS/screen_d8_solutions.py" "$m"
  done
)
python3 -B "$TOOLS/stage_d8_tuned.py" .
python3 -B "$TOOLS/stage_tp248.py" . tx48c
bash gotx48c.sh valid_248c --tp 2 --dp 4 --ep --dp8-engram --devices 8,9,10,11,12,13,14,15 --port 33850 --budget 128 --seqs 16 --stripe-new --draft-sample greedy --drafts 5
```

目标模型和草稿模型均保持原有的计算顺序。TP2 每个 rank 取一半路由行，专家计算完成后在 1536 维隐空间恢复原顺序，再投影回 3072 维。共享专家保留自身的张量并行。Engram 表按 EP8 分片，交换返回完整的 16 个头，每个 TP rank 独立执行全量 Engram 投影，避免重复求和。用新目录启动后核对每个 rank 的 41 层对照、实际命中的 DG80_CAPTURE 和 HY4_H16_FULL 标识。

将同一组八卡服务限制调整为最多 64 条在途请求时，DP8 要给每组 8 条，TP2×DP4 每组 16 条。在新候选脚本中同步设置 max-num-active-seqs 和 max-num-seqs。原 200 条回放集无法同时满足高于 20 并发、每档至少 10 倍并发的请求数。pressure_d5.py 复用原客户客户端，单独输出 C32、C64 等压力测试结果，不能并入客户连续达标档。它会核对实际容量、每个 DP 的缓存计数和抢占，还会记录运行与排队请求数。

sim_d_sweep.py 的第一个参数是以 256k 和 1m 为键的 HCUSim 参数字典，第二个参数是尚不存在的 JSONL 文件。工具按物理卡数折算单卡吞吐。模拟器缺少本模型的 DFly、EP 分片 Engram 和本地 MegaMoE 调度实现。其原始显存数据及无投机延时只能辅助筛选候选。不要将无投机结果直接除以合成接受长度。

词表投影微测使用 stage_lm_sweep.py。它读取本地 seed 目录中的 D76 两个 C++ 探测器、bind76.py 和 probe.py，生成三套不同词表分片的测试。各自产出的 roc.so 与 lt.so 必须在当前推理容器内编译。探测时指定 HY4_MODEL_ROOT 和 D76_EXPLICIT_MICRO=1，分别执行 python3 -B probe.py roc 4,8,16 和 python3 -B probe.py lt 4,8,16。微测覆盖的是首个分片，服务上线前还需要逐 rank 校验。

### TP2 分片与 DFly5 词表投影

TP2 的分片函数和收集函数各自注册一个 Torch 算子。第一个算子在奇数行补齐，第二个算子从原始输入读取有效行数。这样从偶数行捕获的图切到单行占位输入时，路由输出和残差仍然等长。试验中使用 D65 的 MegaMoE 动态库，SHA256 为 9ef7265d7cd7f59d3bb36e1dae64fdcbb75ca6780ebdf7cbcd275504b72d0e42。复测前需要确认本地已安装同版库。

词表头保留 BF16 权重、FP32 输出和逐步修正。按 stage_lm_sweep.py 生成的三个目录分开运行 roc 和 lt，覆盖每个 M 的 NN 与 TN。日志分别以 roc 和 lt 开头，同一后端下的行数不能重复。所有解码图使用单独的编译缓存。运行时核对设备、库、策略和文件摘要，逐 rank 比对 FP32 位模式，只有快于两种基准至少 7% 的实测 NN 方案才会进入表。没有匹配方案的行数沿用原始矩阵乘法。对草稿使用局部最大值时，保留词表分片的全局索引和顺序。模型验证仍使用完整词表。每个 worker 的预检日志要有 D76_READY 和 FP32_BITS_OK，并检查 D76_HIT capture=True 的实际行数。

以下命令需要先准备同版本的私有源码快照和本地 D76 探针，工具目录由 TOOLS 指定。1M 桶的启动配置还要同步换为 327680 的最大长度及 4.042 的合成接受长度。两桶在独立目录执行。

```bash
python3 -B "$TOOLS/stage_local_head.py" . lm301 1
python3 -B "$TOOLS/stage_local_head.py" . lm302 2 --local-max
python3 -B "$TOOLS/stage_local_head.py" . lm304 4 --local-max
python3 -B "$TOOLS/stage_local_head.py" . lm304s 4 --local-max --long-context
```

本目录中的工具用于隔离试验，未附本地权重、同事的源码包、设备二进制及实测输入。单算子结果不能替代客户客户端的端到端结果。

## TP4 路由投影和大批量通信对照

使用上面的 TP4 DFly5 词表头工作区 `lm304` 或 `lm304s`，以及经过 TP2 验证的 `tx48d` 绑定器。在同一设备和运行库复测路由与升降维投影。每个候选需在 41 层通过 164 次逐位比较，耗时至少降低 5%。本版 rocBLAS 绑定器限定在 128 行以内。大于 128 行时保留原来的投影实现。工具还核对节点上的绑定器和本地库指纹。变更库文件、权重或硬件后需要重新验证。

```bash
# 追加两个独立调优点，沿用上文的环境和隔离方式
(cd ../tune80 && for m in 72 96; do python3 -Bu local_sweep.py "$m" >"ret$m.log" 2>&1 || exit 1; done)
python3 -B "$TOOLS/stage_tp_gemm.py" lm304 rt304 6 12 18 24 36 48 72 96
python3 -B "$TOOLS/stage_tp_gemm.py" lm304s rt304s 6 12 18 24 36 48
mkdir ../arwide30
HIP_VISIBLE_DEVICES=0,1,2,3 python3 -Bm torch.distributed.run --standalone --nproc-per-node=4 "$TOOLS/bench_ar.py" --chain 16 --diagnose --wide >../arwide30/diag.log 2>&1
```

诊断程序会将与 RCCL 逐位不同的比较报告为失败。保留原始退出状态和完整日志，逐项确认所有轮次、设备与参考值。只有在单独进行数值验证的实验里才允许使用下列候选。AITER 与 RCCL 的归约顺序不同。实验脚本要求四个 rank 的结果一致，在 9 次回放中与 CPU 双精度相加再舍入的结果一致，且中位数至少快 10%。任何缺失或协议不符都应停止这项实验。下列命令使用新目录预检，不会直接运行基准测试。

```bash
python3 -B "$TOOLS/stage_wide_ar.py" .
bash gortw304.sh check_ar --tp 4 --dp 1 --devices 0,1,2,3 --port 34040 --budget 512 --seqs 32 --fraction 0.855 --draft-sample greedy --drafts 5
```

## 大并发 DFly5 的 TP4 选词、稀疏索引和同卡数对照

使用独占的 4 张 gfx938，按上面的步骤建好 rtw304。命令中的 TOOLS 是本目录绝对路径，当前工作目录是独立候选的父目录。每次试验使用新建的目录名、独立端口和全新缓存。H16 还需要上面 EP8 核对过的本地 mqa19 运行库、scores.py 和 finish.py，工具会验证指纹。

```bash
python3 -B "$TOOLS/stage_tp_index.py" rtw304
export HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=hcu_adapter VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH="$PWD/q16w304:$TOOLS"
HIP_VISIBLE_DEVICES=0 python3 -B "$TOOLS/verify_tp_index.py" h16.json
HIP_VISIBLE_DEVICES=0,1,2,3 python3 -B -m torch.distributed.run --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=33813 "$TOOLS/bench_draft_max.py"
python3 -B "$TOOLS/stage_draft_max.py" q16w304 nw304 draft_max.json
bash gonw304.sh check_new --tp 4 --dp 1 --devices 0,1,2,3 --port 34180 --budget 512 --seqs 32 --fraction 0.885 --draft-sample greedy --drafts 5
```

只有逐行选词和索引核对都通过后再进行服务测试。四卡选词同时核对随机数、相同打分、最后一列、NaN、正负零及无穷值，计时采用四个 rank 的最慢值。选择每个实际行数下的独立配置，保留未测行数的原有路径。只适用于贪心草稿，保持五次串行修正。目标模型仍输出完整 logits。确认四个进程在图捕获阶段打印 TP4_H16_FULL 和 TP4_DRAFT_MAX。记录启用的行数和 KV 跨页步长。该检查不能代替模型精度验收。

同卡数对照可在两组独立 TP4 都已完成预热后运行。每个实例只接收基准数据集的一半，合并后的输入集不变。使用两路最早起始至最晚结束的时间折算 8 卡单卡 TPM，核对计时窗口重叠、在途数、命中和抢占。原始 200 条集在 C32 和 C64 不满足十倍并发的最低样本数，结果限于内部诊断。

```bash
python3 -B "$TOOLS/pressure_pair.py" --trials "$A/trial.json" "$B/trial.json" --kit "$KIT" --datasets "$DATASETS" --out pair_check --tiers 32 64 --repeat 2 --bucket 256k
```

## TP4 大并发 GEMM 与 EP8 预处理对照

TP4 使用五个草稿，每条在途请求最多对应六行验证输入。C32 常见 192 行，C64 常见 384 行。实测以图捕获记录为准。下列步骤复用本地提供的 tune80 试验输入、q16w304 和 nw304 目录，目录结构与上节相同。待测版本使用不同目录，服务仍可切回原计划。基准使用真实本地检查点中的 41 层权重和合成激活。每组方案必须通过 164 次逐位校验，并且重放加速至少 5%。没有通过检查的形状沿用原实现。

```bash
ROOT=$(dirname "$PWD")
python3 -B "$TOOLS/tp_wide_gemm.py" "$ROOT"
python3 -B "$TOOLS/tp_wide_gemm.py" "$ROOT" --build
(
  cd "$ROOT/tune384"
  for m in 144 168 192 216 240 264 288 312 336 360 384
  do
    HIP_VISIBLE_DEVICES=0 python3 -Bu local_sweep.py "$m" >"ret$m.log" 2>&1 || exit 1
  done
)
mkdir "$ROOT/verifyHx30"
HIP_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/q16w304:$TOOLS" python3 -B "$TOOLS/verify_tp_index.py" "$ROOT/verifyHx30/result.json" --rows 198 240 288 384
python3 -B "$TOOLS/stage_tp_large.py" nw304
```

8 卡 EP8 另有一个独立的预处理对照。先准备 lm301 与 lm301q_candidate.py。将对应版本的本地 EP8 运行库放到父目录 peer30/s9libs/d94/dg94/deepgemm/mega，保留原动态库文件名及 _w4a8_mls.py。运行 python3 -B "$TOOLS/stage_mega94.py" 生成 mls94 和 gomls94.sh。启动沿用现有 EP8 参数，选择新端口和新输出目录。此版本的准备核会在同一流上初始化两个状态位，检查非法专家编号和非有限值后，合并为一个异步断言。工具会核对新旧运行库和接口，缺少对应版本时停止。启动后检查 8 个 rank 的 EP8_D94_CAPTURE 和每层的 QUALIFIED_EP8 记录。原运行库、模型和私有数据均不随仓库分发。

## 单机 DP8 的调度信息同步

每个进程在执行模型前交换 7 个 int32 字段，8 进程共 224 字节。在适配层的同一进程组上保留原有求和操作，单独测量共享内存传输。需要同一主机、同一 IPC 命名空间、HCU 适配层及匹配的 sgl-kernel CPU metadata 库。先在没有设备可见性的 8 个进程中核对原生和共享内存传输的一致性。以下命令在实验容器中运行，每次创建独立的结果目录。

```bash
mkdir ../cpuVote30
HIP_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 python3 -B -m torch.distributed.run --nproc-per-node=8 --master-addr=127.0.0.1 --master-port=34321 "$TOOLS/probe_dp_metadata.py" ../cpuVote30/stats.json
python3 -B "$TOOLS/stage_ep8_shared.py"
```

需要前文的 mls94、EP8 本地适配文件 flash_dp_metadata.py 及相同的试验目录结构。gosm94.sh 在新目录下只为 EP8 试验选择共享内存同步，保留原生工作进程的图捕获和掩码处理。确认 0 至 7 号 rank 均记录 DP8_LOCAL_SUM_READY，未生效的结果不能计入优化组。若初始化协商失败，所有进程沿用原始通信。运行期间异常需重启整个进程组。CPU 对照只计 64 次操作的均摊耗时，服务收益另用 pdbench 评价。

### 运行时开关核对和长输入试验

`gosm94.sh` 传入两个 DP 开关，适配层还检查 `VLLM_HCU_USE_CUSTOM_OPS`。默认关闭时两项 DP 设置可能完全不生效。此时只记录 V94 对照数据。检查 8 个 rank 的就绪记录后才能标注共享内存生效。以下命令在已有 sm94 的实验目录下执行，每次生成一个独立的启动脚本，保留未修改的对照。

```bash
python3 -B "$TOOLS/stage_shared_long.py" --bucket 1m
python3 -B "$TOOLS/stage_shared_long.py" --bucket 256k --master
python3 -B "$TOOLS/stage_shared_long.py" --bucket 1m --master
```

脚本分别生成 `gosm94long.sh`、`gosm94ops.sh`、`gosm94longops.sh`。主开关作用于整个进程，可能同时改变其他算子，单凭两个版本的差值不能归因为 CPU 同步。两档使用 5 个草稿，合成平均接受长度分别为 4.4575 和 4.042。长输入设置 `--max-model-len 327680`。各档使用对应的客户端数据、独立编译目录和独立端口。

TP4 对照可运行 `python3 -B "$TOOLS/stage_wide_ar.py" "$PWD" lw304`。该扩展只重选超过 192 行的已测规约。需要本机完整重放 40 组形状，每组两个实现各 9 个计时样本，分别验证数值和计时。候选的 BF16 求和顺序可能与 RCCL 不同，需另做模型精度验收。

### 用同一份 EP8 算子库对照两套路由实现

实验依赖经过授权的内部二进制。把校验过的 LDS 版本放到实验工作目录的相邻目录 `../peer30/s9libs/d98/dg98/deepgemm/mega/`。保留前文的 sm94 基线和两个开启自定义算子的启动脚本。以下命令只在新目录生成候选。在 CPU 上运行测试时，安装 PyTorch 才能覆盖数值判错部分。

```bash
python3 -B "$TOOLS/stage_mega98.py"
(cd "$TOOLS" && python3 -B -m unittest test_mega98 test_ep8_checks_cpu)
```

- 选择 `gosm98ops.sh` 或长输入的 `gosm98longops.sh`。加上 `--ep8-tail 3` 或 `--ep8-tail 5` 对照原有实现和片上直方图实现。两个试验都保留相同的映射预处理和 DeepEP 数值检查。使用 `native` 后缀的版本单独关闭共享内存元数据同步。
- 每个 DP 预留 8 个序列槽，`--ep8-active` 指定单个引擎最大活跃请求数。总并发 16、32、48、64 分别使用 2、4、6、8。每次改变上限都需要独立的启动目录。吞吐测试前核实实际活跃数、排队和前缀缓存命中率。
- 在图捕获前，对相同权重和路由，先比较 DeepEP、原生 MLS、映射和分块路径，再在同一个库里切换 3 和 5。覆盖每个 DP 的 6 到 48 行、空闲 rank、全掩码、非连续掩码和热点专家。要求后两种路径输出有限且逐位一致。任何 rank 失败都不记录候选性能。
- 服务就绪之后用 `python3 -B "$TOOLS/ep8_tail_checks.py" "$RUN/dispatch_checks" --variant 5` 核查 8 个 rank、41 层和全部验证图形状，版本 3 使用 `--variant 3`。启动日志另需确认 MLS 生效，以及共享内存组的 8 条就绪记录。这些数值和覆盖检查无法替代端到端精度验收。

### 单 D 的逐行掩码和静态专家重排

`python3 -B "$TOOLS/stage_ep8_live.py"` 在 sm98 旁边生成 lr98。使用 `golr98ops.sh` 或长输入的 `golr98longops.sh`。保持每个 DP 的容量 128 行、8 个请求槽。先在不带重排和校准参数的服务上测量逐行掩码的独立影响。此时由设备上地址固定的掩码标出活跃行，图捕获和空闲 rank 保留全零掩码。

在另一份新服务上增加 `--ep8-count`，该进程只采样。所有请求排空后才设置开始和结束标记。每个 rank 记录 41 层的累计逻辑专家计数，另外保留最多 512 步专家直方图用于重放。每个直方图包含 512 个逻辑专家和一个无效槽。计数开销不进入吞吐数据。以下示例在独立的 256K 校准服务上执行。

```bash
python3 -B "$TOOLS/ep8_calibrate.py" --trial "$RUN/trial.json" --kit "$KIT" --datasets "$DATASETS" --bucket 256k --concurrency 16
```

1. 核对 8 个 rank 的步数、有效 Top-16 路由数和累计计数。按时间把最近的样本分成前 75% 和后 25%。前段生成并选择映射，后段估算每步最忙卡的路由数、16 行和 64 行分块数。估算不包含真实通信与计算时间。
2. 查看 `$RUN/calibration/plans/report.json`。校准器同时生成原序、总路由数均衡和考虑分块的三种映射。可以单独用 `ep8_replay_routes.py "$RUN/routes" "$NEW_OUTPUT" --plugin "$PWD/lr98"` 从已有的校准记录复算。对照组的原序表名为 `identity.json`。
3. 新开使用相同参数的服务，增加 `--ep8-map /absolute/path/to/plan.json`。配置中固定本次映射的 SHA256。各层仍是 512 个专家、每个 rank 64 个、零冗余。权重和量化比例按物理位置加载，路由预处理只执行一次逻辑到物理转换。回退时按相同位置访问。拒绝不完整映射、运行时 EPLB 和有副本的配置。
4. 8 个 rank 的 41 层都要核验 `EP8_LIVE_MODE` 的实际模式。对照、计数、重排分别为 keep、count、move。使用相同的预热、请求和合成接受率重新跑独立计时，并继续核对模型输出。不同模型的专家热度不可直接套用。

### 启动后检查

在发压前运行 `python3 -B "$TOOLS/ep8_proof.py" "$RUN" 256k`。1M 使用参数 `1m`。工具核对图捕获、DFly5 合成接受长度、8 个 rank 的通信与 MoE 日志、逐层分派记录和源码摘要。日志中需要保留带 rank 的启动信息。如果结果包含 `"profiled": true` 或 `"mode": "count"`，只用于诊断。正式计时要使用单独的无采集进程，且总并发不高于输出中的 `max_concurrency`。启动检查只验证配置和执行路径，端到端指标另按客户端结果核对。

### 定位单步耗时

1. 在试验目录运行 `python3 -B "$TOOLS/stage_ep8_events.py" sm98`，生成诊断副本 ts98。需要逐行掩码时，输入 lr98，生成 tl98。使用对应的启动器，保留与基线相同的草稿数、接受长度和容量。计时事件与 PyTorch Profiler 分开采集。
2. 发压时给 `pressure_d5.py` 增加 `--events`。所有 rank 每 12 个符合条件的步最多抽取一条记录，覆盖准备、主模型、采样、草稿准备、草稿推理、收尾和下一步的间隔。通过当前流的事件查询已完成样本。采样可能扰动耗时，输出只用于定位瓶颈。
3. 运行 `python3 -B "$TOOLS/ep8_stage_report.py" "$SERVER_LOG" "$RESULTS/c16r1_summary.json"`。仅统计邻近各 rank 活跃数一致、无排队的观测点且本地请求数符合预期、无填充、使用完整图的记录。客户端每 2 秒采样一次，不能据此证明所有 rank 同步执行了相同请求数的每一步。各 rank 分别统计，不叠加时间，各阶段中位数之和也不等同于整步中位数。生产式测试须切回无事件副本。

### 跨层 iHC 融合试验

`python3 -B "$TOOLS/stage_ep8_chain.py" sm98 "$CORE"` 生成 cs98，lr98 生成 cl98。CORE 指向本地 vLLM 的 `models/hy_v4`。试验在进入 Engram 的前一层和最后一层保留原有残差写回。其余层把前一子层的 post、当前子层的 pre 和 RMSNorm 放到同一组算子，保留两个 BF16 舍入点。EP8 的四处 Engram 仍使用对应的预取行。预归约沿用 2048 列和 4 个 warp。

使用同一容器的独立空闲卡，设置 `PYTHONPATH` 指向 cs98。在实际服务前分别以 `--entry attn` 和 `--entry mlp` 运行 `python3 -B "$TOOLS/verify_ihc.py" --ep8 --src "$PWD/cs98" --model "$MODEL" --out "$OUT"`，两次使用不同的 OUT。该命令在多组真实权重、合成输入下比较分开执行与融合执行的残差、门控和归一化输出，检查图回放和输入变化。RMS 误差门槛用于内部筛选。比较时应保留输入语料和整机输出一致性检查。若不能通过，回到 sm98 或 lr98。

### 按请求上限限制 H16 打分宽度

仅用于 256K 桶。执行 `python3 -B "$TOOLS/stage_ep8_score.py" sm98` 生成 bs98，lr98 生成 bl98。保留服务最大长度 262144 和 KV 布局。仅当本步所有活动请求的最大序列长度加 6 个查询位都不超过 131072，才允许使用打分宽度为 32768 的完整图。任意 rank 不满足时，通过已有的 DP 同步协议共同回到原来的动态图外路径。不要在该试验上开启微批次、启用多个图长度分组或用于 1M。

启动前，使用单张空闲卡，令 `PYTHONPATH` 指向 bs98，执行 `python3 -B "$TOOLS/verify_ep8_score.py" "$OUT" --src "$PWD/bs98"`。脚本分别捕获 65536 与 32768 列的图，核对所有 2048 个输出位置、因果边界、无效行、并列值和随机页表。检查 6 至 48 行每种规格，所有输出须逐项一致。宽度变化不代表有效 KV 读取量同比变化，计时另用端到端 200 请求对照。

### 在 FlashMLA 的输入缓冲区直接生成物理位置

用 `python3 -B "$TOOLS/stage_ep8_slots.py" sm98` 生成 ps98，lr98 生成 pl98。仅处理独占索引组的完整 Decode 图，保持生产者事件等待。滑窗 H64 映射前 512 列，压缩注意力 H32 保留 2048 列。遇到预填充、共享索引组、DCP、HiSparse、LSE、非标准布局或未匹配的查询头数，继续使用框架原路径。禁止把共享的逻辑索引原位传给可能重排输入的 FlashMLA。

运行 `TRITON_INTERPRET=1 python3 -B -m unittest test_ep8_slots` 比较 CPU 参考结果。在单张空闲 gfx938 上设置 PYTHONPATH 指向 ps98，再执行 `python3 -B "$TOOLS/verify_ep8_slots.py" --src "$PWD/ps98" --out "$OUT"`。逐项对照本机 vLLM 的转换结果和逻辑输入，完成 48 组图回放检查。这里的微测不覆盖跨流等待和后继 FlashMLA。启动后以 8 个进程、每种图尺寸和两种宽度的命中记录作为启用依据，最终用单独的无采集服务核对性能和输出。

### 合并 IndexPool 旋转、量化及写入

`python3 -B "$TOOLS/stage_ep8_index.py" sm98` 生成 xs98，lr98 生成 xl98。仅匹配 TP1、DP8、EP8、DFly5，索引头数为 16，压缩比为 4。每次前向按流和输入缓冲区复用查询角度与请求范围。所有层分别计算键的位置、尾部和页表写入。角度沿用 Torch 三角函数，在 Hadamard 变换前显式还原 BF16 舍入，之后使用原有次序量化。每页存放 8192 个 FP8 值和 64 个 FP32 缩放系数。图外或条件不匹配时执行原有逻辑。

1. 用 `TRITON_INTERPRET=1 EP8_INDEX_BASE="$PWD/sm98/hcu_vllm_das/models/hy_v4_flash" python3 -B -m unittest test_ep8_index` 运行 CPU 字节对照。在安装了 HCU Triton 的容器内将三种设备可见性变量都设为空，使用 `python3 -B "$TOOLS/compile_ep8_gfx938.py" "$EP8_INDEX_BASE" "$LOG"` 检查 gfx938 编译。该步骤无需显卡。TOOLS 目录中要同时包含上一节和本节使用的脚本。
2. 在一张空闲卡上用独立解释器设置 PYTHONPATH 指向 xs98，执行 `python3 -B "$TOOLS/verify_ep8_index.py" --src "$PWD/xs98" --out "$OUT"`。覆盖 6 至 48 行、两种页面跨度、页表变化与无效组，所有 FP8 值、缩放系数及原始页面必须逐字节一致。微测计入本层三角函数的计算。
3. 通过单卡对拍后再启动八卡试验，核对每个 rank、每种图尺寸都有键写入与查询量化的捕获记录，另用无采样服务对照整步和 TPOT。

### 逻辑路由输出时处理填充

执行 `python3 -B "$TOOLS/stage_ep8_mask.py" sm98` 生成 ms98，lr98 生成 ml98。使用框架原有的逐行填充标志，在 Top-16 归一化后对填充行直接写入专家 ID −1、权重 0。保留原有的 FP32 sigmoid、偏置、并列值排序、归一化累加顺序和逻辑专家编号。专家映射仍由通信前处理完成，空闲 rank 的活动掩码独立保留。

使用独立单卡运行 `python3 -B "$TOOLS/verify_ep8_mask.py" --src "$PWD/ms98" --out "$OUT"`，PYTHONPATH 指向 ms98。比较原有两次填充和融合版本，对照并列值、接近并列、全填充、部分填充、无效行 NaN、图回放和两种索引类型。每个 rank 和每种图尺寸必须记录命中。离线编译脚本也会检查两种索引类型的原始和融合内核。

### 将单项试验合并，核对编译后端

在前述独立试验都生成于同一工作目录的情况下，可从 sm98 或 lr98 一次构建多个改动。后续的组合必须使用已通过各自设备验证的项目。在源目录和命令行文件上校验摘要，相同模块只读取一次，按固定顺序修改。目标目录必须为新路径，不覆盖已有试验。

```bash
EP8_MIX_ROOT="$PWD" EP8_MIX_CORE="$CORE" python3 -B -m unittest discover -s "$TOOLS" -p test_ep8_mix.py
python3 -B "$TOOLS/stage_ep8_mix.py" sm98 es98 fx
python3 -B "$TOOLS/stage_ep8_mix.py" sm98 mix1 slots index mask
python3 -B "$TOOLS/stage_ep8_mix.py" lr98 mix2 slots index mask score chain --core "$CORE"
```

单独的 fx 配置使用 vLLM 的 eager 编译后端并关闭 AOT 编译，保留模式 3 和完整图回放。提供该配置是为了对齐同事的实验，检查图融合及其实际收益。启动检查会拒绝强制 Eager 服务及后端不匹配的记录。其他选项 chain、score、slots、index、mask 依次对应上文的五项试验，只有 chain 要求 CORE，加入 score 后仅生成短桶启动文件。追加 events 的变体只可分阶段计时，禁止用于成绩、同时采 trace 或校准专家。混合版本和单项共用每项命中的检查。

### 核对主模型 INT8 投影与 trace

`python3 -B "$TOOLS/ep8_projection_audit.py" "$RUN" "$OUT"` 从八个 rank 的计算图统计输入和输出维数。RUN 指向包含 trial.json 的试验目录。在完成独立采集后追加 `--trace`。采集要求程序启动前设置 `HIP_GRAPH_ACCUMULATE_DISPATCH=0`。脚本以最长的设备标注流选取解码窗口，对窗口内的多流活动取并集计算空闲时间，按每卡实际并发和行数分组。

基线的每个主模型前向有 207 处 INT8 投影，其中 41 层注意力的 Q、门控、输出投影各 41 处，42 层前馈的两类投影各 42 处。计算图识别的是逻辑操作，单独检查捕获时的库和设备实际执行的内核。若数量不一致，先核对采集是否完整、是否包含额外草稿或采样操作，再识别回退。内核名本身不能证明具体 hipBLASLt 方案生效。多流活动时长不能直接相加作为可减少的延迟。

### DP8 注意力门控和共享专家的 INT8 量化

从主模型的 Inductor 产物确认两处点运算后还会调用动态量化。注意力计算 FP32 sigmoid 和乘法，再把结果写成 BF16。共享专家先计算 SiLU 乘积，再写成 BF16。该试验保持这两个各自的舍入位置，合并行归约、量化和写出，仍调用原来的 INT8 投影。只改主模型第 1 至 41 层。第 0 层、DFly 草稿、单独的图外执行以及量化权重均保留原路径。不能将该融合用于 fx 后端。

1. 用 `python3 -B "$TOOLS/stage_ep8_act.py" sm98 as98` 创建独立试验。默认选择只是候选，不能凭离线编译作为开服依据。离线工具同时编译 3 种宽度的多种工作组与除法选项。
2. 在单张空闲 gfx938 上，设置 PYTHONPATH 指向 as98。运行 `python3 -B "$TOOLS/verify_ep8_act.py" --src "$PWD/as98" --out "$OUT"`，对比 Inductor 激活和 Core 动态量化，检查每个 INT8 值和 FP32 比例的位表示。覆盖 6 至 48 行全部图规格，并在图回放之间改变输入。
3. 用 OUT 中的 recommended 选择范围。格式为以逗号分隔的宽度、除法模式和工作组 wave 数，p 表示精确除法，f 表示普通除法。1536 对应共享专家，8192 和 16384 对应两个注意力门控宽度。16384 列的 2 wave 版本存在寄存器溢出，不予使用。任一组数值有差异就排除该组。推荐器要求 12、24、36、48 行的耗时比中位数低于 0.95，且所有四档的耗时比均低于 1.04。若没有可选项，保留原路径。
4. 在新目录用 `stage_ep8_act.py sm98 chosen1 --widths "$RECOMMENDED"` 构造入选组合。也可把同一参数传给 stage_ep8_mix.py 的其他 Inductor 组合试验。每个进程必须对每个入选宽度和行数记录图捕获，检查八个 rank 的日志和实际 kernel，再在同一组卡上做无采样端到端对照。

### DFly5 的 32 头稀疏注意力

主模型保留既有分派。草稿模型每个请求有一个锚点和 5 个草稿，稀疏索引从 2048 加 6 列后按 128 列补齐到 2176。原生 32 头试验保留完整 2176 列、全部 5 层和原来的串行词表投影。未启用时沿用补齐 64 头的旧路径。

1. 从 sweep 目录运行 `python3 -B "$TOOLS/stage_ep8_draft.py" sm98` 生成 hs98。对 lr98 重复生成 hl98。
2. 先在单卡上用 `PYTHONPATH="$PWD/hs98" python3 -B "$TOOLS/verify_ep8_draft.py" --src "$PWD/hs98" --out "$OUT"` 验证。保持部署时的 FlashMLA 和 FP8 KV 存储格式。比较 6 至 48 行、两种页步长和两种 Q 步长的图回放，逐一检查带洞、尾部填充、重排和正常索引下的输出与 LSE。绝对容差 0.001，相对容差 0.01。检查五层合计收益和图内权重投影开销。
3. 通过设备验证后先做单变量对照，核对八个进程各 5 层和 8 个图规格均有 H32 记录。组合试验可向 stage_ep8_mix.py 添加 draft。对独立草稿词表头或锚点布局不同的模型禁用此试验。

### EP8 的 INT8 小矩阵调优

先用旧服务八个 rank 的主图确定 207 处投影和 10 组权重形状。42 组 gate 和 up 各自拼成一个权重，因此对应 249 个 INT8 权重张量。只取输入激活行数为 6 的倍数的图规格。LightOp 把权重传作 A，激活传作 B，命令行 N 等于每个 rank 的激活行数。例子中的 N 为 12，适用于全局并发 16 且每个 DP 有两个完整请求的情形。

在试验容器内使用一张空闲卡，清除 HIPBLASLT_TUNING_FILE、HIPBLASLT_TUNING_OVERRIDE_FILE 与 HIPBLASLT_TENSILE_LIBPATH。指定工具、模型、hipblaslt-bench 和既有主图目录。输出目录必须尚不存在。

```bash
HIP_VISIBLE_DEVICES=8 python3 -Bu "$TOOLS/ep8_int8_tune.py" --model "$MODEL" --baseline "$OLD_RUN" --bench "$BENCH" --out "$OUT" --rows 12
```

1. 校验实测过的工具与库版本。先获取默认算法，再枚举全部解。候选需在独立进程重新读入对应的覆盖文件，实际编号和内核名称匹配。
2. 用四个独立的 LightOp 进程按原始、候选、候选、原始的顺序，回放所有相关层的实际 INT8 权重和四组可复现的合成激活。每个进程有独立后端缓存。将只有 kernel 采样或形状匹配、未通过数值一致性验证的条目排除。
3. 仅当输出摘要相同、内核名验证通过、两轮均快于原始组且平均改善高于 3.5% 时生成 qualified.csv。shortlist.csv 只用于回放。核对 guard.json 后才可在独立服务中对照 qualified.csv，仍需进行端到端精度检查和无 profiler 的延迟、吞吐复测。其他并发独立测 24、36 和 48 行，不从短桶小并发外推。

### DP8 调度侧投票

在共享内存 SUM 基础上增加 `vote` 候选。用一个 7 行 8 列的 CPU 数组传入本 rank 的数据。每次等待八个 rank 的 SUM 完成，再统一读取各列处理不等长请求、空闲 rank、图规格、草稿跳过和请求数。禁用实际同步或微批处理时走原流程。每一步独立分配，上一轮仍持有的视图保持有效。

先运行 `python3 -B "$TOOLS/verify_ep8_vote.py" "$CORE/v1/worker/gpu/dp_utils.py"`。使用已核对版本的原始函数和模拟 SUM 比较 2,432 组结果及通信调用数。计时包含本地投票生成和解析，不包含真实进程等待。只在共享内存版本使用 `stage_ep8_mix.py sm98 vote1 vote`，要求 8 个进程全部有 EP8_VOTE_SUM 和 DP8_LOCAL_SUM_READY 记录。

### DFly 词表分片独立实验

HY4-Flash 用的是共享 BF16 词表头，5 个草稿依次利用前一位置的预测。单次投影只做宽度分片，保持 FP32 输出和全词表贪心选词。每个试验组收集隐藏状态，各自计算连续的一段词表，再交换每行的最高值和位置。分片内外并列均取最小的全局编号。这个探针只运行在独占的八张卡上，不修改服务。

```bash
mkdir "$OUT"
python3 -B -m torch.distributed.run --standalone --nproc-per-node=8 "$TOOLS/verify_ep8_vocab.py" --model "$MODEL" --src "$PWD/sm98" --out "$OUT" --parts 8 4 2 --rows 2 4 8
```

对比原来的 D76 图回放，计时包含两次集合通信，报告每轮八张卡中耗时最大值的中位数。校验比较所有分片的 FP32 位表示及最终 token ID。测试用 12 组输入，其中包括全零和权重行。未计入的额外校验通信只用于验证。仅当误差为零且收益充分时才考虑接入，服务必须在处理不等长请求、空闲 rank、跳过草稿等分支时始终保持集合通信的参与者和次序一致。

### 长输入接入和 DP 路由

在 `stage_ep8_mix.py` 中指定 api2、api4 或 api8 中的一项。默认保持单 API 原入口。实例仍有 8 个 DP 引擎，API 进程数单独控制。每个前端指定两个 renderer 线程。相同的图、模型、DFly5、服务并发限制和触碰缓存步骤下，比较单 API 与多 API 的影响。

```bash
python3 -B "$TOOLS/stage_ep8_mix.py" sm98 f8s98 api8
python3 -B "$TOOLS/stage_ep8_mix.py" lr98 f8l98 api8
```

- 独立进程共用有界内存，最多保留 4096 个完整输入及其 salt 的摘要。只提示已接收过该输入的 DP 引擎编号。框架负责计算、缓存校验、请求所有权、结束和中止。不会存储请求原文、模型结果或绕过计算。显式指定 rank、结构不适用、锁超时或较高缓存压力时交给 Core。热身后需核实实际缓存命中率、每个引擎执行量、冷请求和溢出数。
- 用进程管理器原有的 target_server_fn 入口，只在前端进程内设置路由，不改已安装的 vLLM。检查 EP8_API_ATTACHED 是否覆盖 0 至进程数减一的每个编号，PID 不能重复。用日志的 EP8_API_HINTS 检查冷请求、命中和回退。
- 探针中流式事件可包含多个 token，间隔并非单个 token 的 TPOT。对比客户端长间隔出现时间、其他请求入场时间、执行端事件计时和等待请求量，避免把前端阻塞、设备停顿、事件积压后集中返回重复计时。以原客户脚本的平均 TPOT 和每卡输出 TPM 评估。

### 分开验证请求到达与解码速度

- 从同一个 sm98 或 lr98 生成两个版本。在原有选项后加 ids，使用本机已有的打包函数，将新请求中长度大于等于 8192 且可表示为非负 INT32 的普通列表，转为连续数组交给原来的写入池。短列表、负数、越界和特殊类型保留 Core 路径。该开关只用于单 D，不改变模型输入、采样和 UVA 轮换。启动时检查 EP8_IDS_BOUND 覆盖 0 到 7，正式比较前用全量预热检查每个活跃 rank 都有 EP8_IDS_HIT。无命中时不能归因于打包。
- 用 `python3 ep8_arrivals.py c16_r1.json c16_r2.json` 对原始请求时间戳做分析。先用每个请求的所有流式事件间隔之和除以实际输出长度减一，核对平均 TPOT。然后取所有请求开始至首词的时间并集。事件间隔必须与某次等待有正长度交集才归入 pending，跨边界的整个间隔计作一次。long_pending 和 long_free 默认只计大于等于 100 ms 的间隔。事件间隔可包含多个输出 token。
- pending_wall_pct 是首词等待窗口并集占观测墙钟的比值。overlap_per_token_ms 只累计解码部分与该并集的真实交集，long_gaps_per_token_ms 是所有长间隔对 TPOT 的贡献，两项有重叠。二者都可能包含正常计算，不能作为可节省耗时。报告不输出请求内容。

### 单 D 的长请求接入图

- 旧版把主模型图上限和草稿校验行数绑在一起。单 DP 并发槽 8，DFly5 对应主模型纯解码最多 48 行。单 D 仍可能收到命中前缀之后的输入尾段，排入本轮的行数可以超过 48。此时优先检查同步后的主模型描述符。
- 给 `stage_ep8_mix.py` 加 `--admit 48` 做原图范围对照，或者用 `--admit 128` 对齐同事的混合批处理图。两边都保留 128 的调度预算和 8 个槽，纯解码 FULL 档和草稿上限不变。建议先用 lr98 逐行屏蔽填充，同卡位相同并发交叉复测。抓图后核对 EP8_ADMISSION_BOUND 的 8 个 rank 和目标上限。EP8_ADMISSION_HIT 只记录真实 prepare 调用，local 表示实际行数超过 48，remote 表示被同步后的图填充到 48 行以上。不记录 token 或请求标识。只在预热中命中不能证明计时阶段也命中。
- `python3 verify_ep8_admission.py /path/to/vllm/v1/worker/gpu` 离线回放固定版本 vLLM 的图描述符选择和八路投票。假设图已捕获，覆盖本地常见非命中尾段、单轮 128 预算截断和纯解码。脚本不执行 GPU，也不验证图中设备算子的正确性。用 `ep8_arrivals.py` 和服务端 inter_token_latency_seconds 对比长间隔，另查每卡输出 TPM、实际接受率、命中和抢占。

### 主模型旋转位置编码

- 旧版 Inductor 输出里每层包含查表选轴、复制并旋转 Q 和旋转 K。使用 `--rotary 8x2,16x2` 构建独立的 H32 与 H64 候选，每项分别指定一个程序处理的头数与 wave 数。只为 TP1、DP8、EP8、DFly5 的主模型编译路径开启。保留三轴位置，保留 K 输入和 Q 的前 192 个通道，Q 的后 64 个通道原位写回，单独写 K 的 64 个旋转通道。
- 在原版生成代码中核对 BF16 输入、FP32 两次乘法和加减、最后一次 BF16 舍入。CPU 解释器必须检查 Q/K 输出位模式、K 输入和不同位置步长。仅在确认设备上图回放的输入输出也一致后再加入服务。普通 Eager 的 BF16 中间结果与已编译路径可能不同。
- 在只可见一张空闲卡的进程中，PYTHONPATH 指向对应的独立插件目录，运行 `python3 verify_ep8_rotary.py --src "$SRC" --out "$OUT"`。图微测中两边均有相同的 Q 重置拷贝。后续核对 8 个进程、两种头数以及各纯解码行数的 EP8_ROTARY_CAPTURE，另用服务 trace 验证没有引入额外张量复制。
