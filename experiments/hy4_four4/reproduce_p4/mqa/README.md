# HY4 Flash 的 MQA 排序编码复现

本目录针对 gfx938、64 CU 上的 PCP4/EP4 预填充。FP8 分页 MQA 在写回最终分数时直接生成保持排序关系的编码，后续按该编码选出 Top511。编码不再代表可参与数值运算的原始 logits。生产者与消费者由 `mqa_rank_adapter.paired_api` 同时切换，严禁单独切换其中一端。

## 本地依赖与范围

- 使用已获授权的本地 DeepGEMM Git 仓库，须有提交 `00880bd30d2a78ea94ca0ce9c8b799e917475eb0`。脚本不访问网络，不改动原仓库，不打包上游代码或二进制。
- 准备与当前 HY4 Flash 插件配套的 HCU 运行环境。原验证环境为 DTK 26.10，Python 3.12，Torch 2.13.0，安装的 `deepgemm` 版本以 `g00880b` 结尾。编译需要 aicc、Torch 与 Python 开发头文件。GPU 对照还需要 Triton、LightOp 及 `hcu_adapter.kernels.indexer_topk_lightop` 中的 `select_indexpool_groups` 原生实现。默认从当前 Python 环境定位，若环境使用外部覆盖文件，可显式传入 `--topk-provider "$TOPK_PROVIDER"`。脚本支持原版与解除尺寸特化版的两个已知源码哈希。
- 仅适用于 H16、每头 128 维、每页 64 个位置的 FP8 共享前缀路径。模型服务侧要求连续的 `[rows, 1, 16, 128]` 查询、`[pages, 64, 1, 132]` 字节缓存、连续 FP32 头权重、INT32 有效长度和行步长为 0 的共享页表。宽度须为 64 的倍数，在 512 至 81,920 之间。
- 原实验使用的裁剪源码快照与上述提交在构建所需的 3 个目录、78 个文件上逐项一致。脚本对这些文件、原始头文件、修改结果与自有封装分别校验 SHA-256，仅在临时目录内插入两处输出编码。快照外的文件不在一致性声明范围内。

## 运行方法

在本目录运行。预先设置 `PLUGIN_SRC` 为本分支中包含 `hcu_vllm_das/` 的目录，`DG` 为 DeepGEMM Git 仓库，`MQA` 为两个仓库外尚不存在的独立绝对路径。为校验进程仅暴露一张已分配的空闲卡。若编译器不在 PATH，追加 `--compiler "$AICC"`。

```bash
python3 -B -m unittest -q test_mqa.py
export HCU_ADAPTER_HOST=vllm
python3 -B -u reproduce_mqa.py \
    --src "$PLUGIN_SRC" --deepgemm-root "$DG" --work-dir "$MQA"
```

追加 `--build-only` 只做 CPU 交叉编译，不启动 GPU 校验，不生成可部署的适配器副本。完整校验需重新指定空目录。失败时保留日志，不复用上次的通过记录。

1. 构建原始输出与编码输出两个独立库，分别保存为 `raw/kernel.so` 和 `encoded/kernel.so`。原验证环境的编码库 SHA-256 为 `1292cddbb008c0438febdf232a1e33ba858e697ec0a0f9e5e4e7c952b0aba35c`。编译器、目录等变化可能改变二进制哈希，因此脚本在本机重新验证。
2. 校验 9 行边界值，覆盖短前缀、正负零、无穷、NaN 和次正规数。随后测试 `63 × 576`、`64 × 512`、`1294 × 25920`、`437 × 76672`。每组在初始输入以及两次改动数据后的 Graph 回放中，对比原始有效分数与已安装的 DeepGEMM、编码位、最终有序 Top511，并与 FP32 参考抽样对照。这里关闭另行验证的 fast4，以便独立核验编码路径。
3. 实际结果保存在 `gpu_consumer_edge_cases.json` 和 `gpu_result.json`。只有全部通过并确认库未被替换，才在 `$MQA/src` 中生成更新了库哈希的插件副本，并写入 `gpu_exit.json`。其中 `passed_operator_only` 仅代表算子级检查成功，整模精度与吞吐仍需实测。部署时保留整个工作目录，运行时会读取 `gpu_exit.json`、`gpu_result.json` 及 `encoded/kernel.so`。

## 接入 P 服务

若还需要快速 Top512，先用上述步骤产出 `$MQA/src`，再按 TopK 复现说明将该目录作为 `--src`，服务使用最终的 `$TOPK/src`。否则直接使用 `$MQA/src`。保持原有 PCP4 生产者、模型、分词和缓存配置。

```bash
export PYTHONPATH="$MQA/src${PYTHONPATH:+:$PYTHONPATH}"
export HY4_P_DG_MQA=prefix
export HCU_HY4_FLASH_DG_MQA_LOGITS_MIB=128
export HY4_P_MQA_LOGITS_CAP_MB=512
export HCU_HY4_FLASH_MQA_RANK_ROOT="$MQA"
export HCU_HY4_FLASH_MQA_RANK_EPILOGUE=1
```

启动后分别预热 256K 与 1M，核对四个 worker 的 `HY4 MQA rank epilogue active` 日志、导入的插件路径和实际形状。若需回滚，关闭 `HCU_HY4_FLASH_MQA_RANK_EPILOGUE` 和 `HCU_HY4_FLASH_TOP512_FAST4`，恢复原插件路径并重启对应 worker。源码、构建产物和对照组件各自的许可与分发要求仍然适用。

### 同层临时缓冲区实验

独立测试使用已经装好 fast4 库的 int24 目录。下列命令在空闲的单张 gfx938 上执行，当前目录应可写。模型服务不加载这个副本。

```bash
python3 -B "$MQA_DIR/stage_scratch.py" "$PLUGIN_SRC/hcu_vllm_das/models/hy_v4_flash" day29_scratch
export HCU_HY4_FLASH_TOP512_FAST4=1 HCU_HY4_FLASH_MQA_RANK_EPILOGUE=1
export HCU_HY4_FLASH_MQA_RANK_ROOT="$QUALIFIED_RANK_ROOT"
export TRITON_CACHE_DIR="$PWD/scratch_cache"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python3 -B "$MQA_DIR/probe_scratch.py"
```

默认 off 保留调度元数据，meta 仅对配套编码内核跳过未读的元数据，reuse 另在同一调用中复用分数和 TopK 工作区并直接写入结果切片。图捕获和原生生产者沿用原路径。比较 3 个宽度、不同尾段及两套权重的 Top511 全部有序结果。报告每组 10 次调用的平均墙钟时间与增量显存峰值，不包含服务端排队、模型计算和客户端请求开销。

2026-12-29 单卡合成测试中，三组均通过有序结果比对。下表取四组计时的中位数，每组 10 次调用。使用默认路径作为参考。跳过元数据单项无稳定收益，复用路径仅作为独立实验保留，未并入服务。

|宽度|分段调用数|off ms|meta ms|reuse ms|off 峰值 MiB|reuse 峰值 MiB|
|---:|---:|---:|---:|---:|---:|---:|
|25920|5|4.405|4.408|4.377|175.38|173.26|
|25472|7|5.014|5.013|4.945|187.33|184.81|
|76672|5|4.166|4.175|4.120|172.35|171.49|

本次单进程测试启动出现 ROCT Version mismatch 提示，退出时有 SharedSignalPool 资源告警。进程正常退出，未验证长期资源行为。
