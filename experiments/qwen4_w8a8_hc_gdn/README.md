# Qwen4 W8A8 PLE + DMTP3 单卡长输入复现实验

这套实验基于项目分支的 `d9410986b262dbd432736fa954663d7cceeac362`，使用普通 KV，未开启 HiSparse。仅在指定目录生成实验源码。常规安装不会加载此处的模块。使用单卡 BW1000、gfx936、80 CU、DTK 26.10、PyTorch 2.13、vLLM 0.33.0（g3e7a4f）、Adapter g1acfc2、FlashAttention g658326 和 AITER g77ac14。

## 记录

原始随机 IFB，16 并发，48 条请求，输入各 131072 token，输出各 1024 token。重置缓存、预热后测量，正式请求无前缀命中，保留排队和收尾，全部成功。HumanEval 使用 EvalScope 1.15.0，164 题，温度 0，seed 0，关闭 thinking，并发 32，最多输出 2048 token。

| 配置 | 平均 TTFT 秒 | P99 TTFT 秒 | 平均 TPOT ms | P95 TPOT ms | RPS | HumanEval |
|---|---:|---:|---:|---:|---:|---:|
| 固定主干 | 98.607 | 149.535 | 44.721 | 56.137 | 0.10190 | 同配置另测 157/164 |
| HC + GDN + rocBLAS | 96.713 | 148.907 | 41.146 | 53.044 | 0.10598 | 159/164 |

相对固定主干，平均 TTFT 降 1.92%，平均 TPOT 降 7.99%。单次结果未达到降低 50% 和 30% 的目标。不能据此推断启用 HiSparse 后仍有同样收益。实测 wheel 的 SHA-256 为 `ea91bd6a99d8413e9de2e6eec8f2029d2fe8b59b283aee8dafe3794b862d576d`。重新打包的二进制和时间戳可能不同。

## 构建

在仓库根目录运行。需要本地 Git 已有指定提交，且当前容器已有上述依赖。使用支持符号链接的文件系统解开干净归档。脚本保留 `src/triton_tmp_dir/minimax31_prefill_triton.py` 指向 `../hcu_vllm_das/parallel/minimax31_prefill_triton.py` 的原始链接，清单只计算目标模块一次。更改链接目标或新增其他链接会导致校验失败。

```bash
set -euo pipefail
lab="$PWD/experiments/qwen4_w8a8_hc_gdn"
run=$(mktemp -d)
git -c core.autocrlf=false archive d9410986b262dbd432736fa954663d7cceeac362 adapter_extension | tar -x -C "$run"
python "$lab/stage.py" "$run/adapter_extension" "$run/trial"
python -m venv --system-site-packages "$run/env"
source "$run/env/bin/activate"
HCU_BUILD_QWEN4_GFX936=1 python -m pip wheel --no-deps --no-build-isolation --no-index -w "$run/dist" "$run/trial"
python -m pip install --no-deps --no-index --force-reinstall "$run"/dist/*.whl
```

`stage.py` 核对归档内容，将 BoltOPs TP1 HC 融合行数上限从 10240 扩至 16384，在 GDN 检查点上下文中加载混合批卷积，并核对所有 379 个 Python 文件与实测 wheel 的内容。保留原实验模块名以便逐字节比对。

## rocBLAS

实测使用 12 个 BF16 投影形状，见 [hc.csv](hc.csv)。[selected.csv](selected.csv) 记录每个形状在独立探针中实际命中的内核。3 个形状存在 BF16 舍入差异。进程内匹配形状的其他算子也可能受影响。不要全局替换系统库。

已有实验包时，进入解压目录执行 `bash prepare.sh`，将生成的 `library_gpu5` 绝对路径传给启动脚本。没有现成配置时，可以用 DTK 自带的调优工具和 dcu-infer-pilot 重新搜索。先将 `PILOT` 设为 dcu-infer-pilot 的本地路径。以下用空闲的 0 号卡举例。

```bash
gpu=0
pilot=$(realpath "$PILOT/skills/gemm-tuning/scripts/prepare_rocblas_tuning_args.py")
cp -a /opt/dtk/lib/rocblas/auto_select_test/auto_select_tools "$run/tools"
(
    cd "$run/tools"
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCBLAS_LAYER TENSILE_DB ROCBLAS_TENSILE_LIBPATH
    cp "$lab/hc.csv" csv_size/csv/request.csv
    python "$pilot" --file configs/tuning_args.txt --source csv --hardware-type BW --gpu-ids "$gpu" --cu-count 80 --should-clean 0 --chunk-size 5 --test-times 2 --update-target-config 0
    python Auto_tuning.py
)
lib="$run/tools/optimization_configs/new/config/library_gpu5"
```

调优结果可能受硬件、库版本和计时波动影响。启动脚本核对 [五个调优文件的摘要](rocblas.sha256)，不匹配时停止。新搜索的配置应独立验收，不沿用表中成绩。仓库不分发厂商库、模型或原始数据集。

## 验证并启动

确认模型路径、单卡空闲及本机 29887 端口可用。使用同一虚拟环境，确保 vLLM 入口使用当前 Python。开发接口仅供本机独占压测时重置缓存。

```bash
export HIP_VISIBLE_DEVICES="$gpu" CUDA_VISIBLE_DEVICES="$gpu"
python "$lab/check_conv.py"
python "$lab/check_checkpoint.py"
bash "$lab/serve.sh" "$gpu" "$lib"
```

`LAB_GDN28=1` 仅供此复现实验。仅适用于指定模型布局、AITER 预填充、单条长预填充和投机解码混跑，跳过捕图。首次按布局在状态副本上比较五个输出、卷积历史和状态位，存在额外分配与同步。观察 `GDN28 shadow` 六项均为 True 和 `GDN28 completed`。不一致时禁用该布局的实验路径。启用前检查元数据索引和状态槽有效，沿用固定版本 Core 的映射契约。
