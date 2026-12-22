# HY4 独立 P 长输入吞吐优化

## 修改内容

| 文件 | 改动 |
|---|---|
| [`hy4_standard/attention.py`](../../adapter_extension/src/hcu_vllm_das/models/hy4_standard/attention.py) | 标准 HY4 独立 P 在 PCP16、同步 eager、BF16 等条件下，可启用已有的 Indexer prefill 工作区复用。保留对 Mooncake producer 的 connector 和角色检查。 |
| [`hy4_standard/attention.py`](../../adapter_extension/src/hcu_vllm_das/models/hy4_standard/attention.py) | 纯 P 可启用门控量化融合、strided MRoPE、INT8 Query 复用和 FP8 Indexer Query 打包。门控投影辅助流和 MLA 输出存储复用可分别开启。 |
| [`hy4_indexer_workspace.py`](../../adapter_extension/src/hcu_vllm_das/hy4_indexer_workspace.py) | 保留 `min(128, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB)` MiB 的分组合并上限。块内去重和跨块合并都检查每个 rank 的相邻 logits 峰值，超预算时沿用原生 metadata。 |
| [`hy4_ihc_launch.py`](../../adapter_extension/src/hcu_vllm_das/hy4_ihc_launch.py) | 标准 HY4 VL 的纯文本独立 P 可在原有设备、张量和执行模式检查下调用 Adapter 提供的 BoltOps iHC。用 `HCU_VLLM_HY4_IHC_VENDOR=1` 启用，vendor 路径的最低行数为 378。 |
| [`hy4_megamoe_method.py`](../../adapter_extension/src/hcu_vllm_das/moe/hy4_megamoe_method.py) | W4A8 MegaMoE 的 hang-fix prefill 路径支持通过 `additional_config.hy4_megamoe_prefill_max_rows` 指定每卡缓冲上限，默认 2,560 行，配置范围为 64 到 4,096 且须为 64 的倍数。测试配置使用 3,072 行。 |

插件复用现有 Adapter 和 vLLM Core 接口，可在原 Adapter 上独立使用。[Adapter #399](https://github.com/HYGON-AI/adapter-das/pull/399) 提供额外的原生行窗口直通优化；只有单块纯 prefill 可以使用 compact 输出及 vendor tile 的合计预算，多块和混合 decode 保持原直通预算。R16 JSON 属于部署配置。在独立的 160 条标定请求上采集专家路由负载后的第 20 个引擎 step 生成新布局。按副本均匀分流估算，77 层的最忙卡与平均卡负载比的均值从 1.879 降到 1.002。正式测试沿用原 `best_p` 的 400 条请求。

## 历史 128 MiB、并发 20 测试

原测试归档为 `1216/best_p_optimized`。其中的 `serve_p.sh`、`launch_126.py`、`stop.py`、`run_token_ids.sh`、`p_concurrency_sweep.py` 和 `bench_token_ids.py` 用于复现，`r16.json` 为该轮布局。历史启动使用 vLLM 0.33 和容器内 Adapter，`PYTHONPATH` 只加载归档中的插件 `overlay`。归档未附独立的 Core 和 Adapter 构建清单。

在配有兼容的 vLLM 0.33、HCU Adapter、BoltOps 和 DeepGEMM 的 16 卡 HCU 容器中执行。在其他节点复现时，按实际环境调整 `serve_p.sh` 的 P 节点 IP、RoCE 网卡、可见设备和模型路径，并让 `bench_token_ids.py` 使用同一模型路径。客户端需要 `aiohttp` 和 `transformers`。

```bash
# 当前目录为 1216/best_p_optimized 归档。
mkdir -p logs runs datasets

HCU_VLLM_HY4_IHC_VENDOR=1 \
  PYTHONPATH="$PWD/overlay" \
  P_MAX_BATCHED_TOKENS=49152 \
  python3 launch_126.py p

# 依次执行。脚本会等待服务就绪，每轮使用独立的 cache salt。
for round in 1 2; do
  bash run_token_ids.sh --dataset datasets/hy4official_410.jsonl \
    --num-prompts 400 --offset 10 --warmup-prompts 10 --unique-suffix-markers \
    --label "r16_pr_${round}_$(date +%Y%m%d_%H%M%S)" 20 || break
done
python3 stop.py p
```

输出在 `runs/summary.jsonl`，逐轮目录保存请求明细和 Prometheus 指标。`serve_p.sh` 通过 `additional_config` 加载同目录的 `r16.json` 并设定每卡 3,072 行。实际配置为 PCP16、W4A8 MegaMoE、128 MiB Indexer 工作区复用、调度批 49,152 tokens、并发 20。每条固定输入 122,112 tokens，输出 1 token，每轮独立预热 10 条并计量 400 条。

评测集 SHA-256 为 `c26b0ec51e218da7aebe46824353271aa487a1a3cce467c4d815b365cb355e48`。两轮请求指纹文件的 SHA-256 均为 `9e4f8a433b10b8328697db1c1e4cbf2d6eab30f8c614fd25b3f903f60a67811e`，与原 `best_p` 的请求指纹一致。

### 实测结果

该阶段在 HCU 测试环境下通过 103 项 CPU 回归。性能表来自该阶段的 16 卡归档，15.30% 的增益包含调度参数和新 R16 布局的共同效果。

| 配置 | 并发 | 成功 / 失败 | 平均 TTFT（ms） | P95 TTFT（ms） | PC 命中率 | 实际 RPS | 整机总吞吐（tok/s） | 抢占 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原 `best_p` | 18 | 400 / 0 | 6,492.88 | 7,331.34 | 94.9686% | 2.7324 | 333,660.94 | 0 |
| 优化配置，原 R16 | 20 | 400 / 0 | 6,789.02 | 8,274.54 | 94.9686% | 2.8967 | 353,728.45 | 0 |
| 优化配置，新 R16 第 1 轮 | 20 | 400 / 0 | 6,247.39 | 7,621.29 | 94.9686% | 3.1477 | 384,375.11 | 0 |
| 优化配置，新 R16 第 2 轮 | 20 | 400 / 0 | **6,240.71** | 7,584.25 | 94.9686% | **3.1504** | **384,704.44** | 0 |

两轮均满足实际 RPS ≥ 3 且平均 TTFT < 7,000 ms。确认轮单卡输入 TPM 为 1,442,630，单卡未命中输入 TPM 为 72,585，对应 1,500,000 和 77,000 门槛的达成率分别为 96.18% 和 94.27%。原、新 R16 布局的 24 条固定贪心输出 token 一致。

## 历史 192 MiB、并发 23 测试

该轮归档为 `1218_1/best_tpm`。复测容器的 Core wheel 为 `0.33.0+dtk2610.torch2130.2611101131.g7364da`，Adapter 基础 wheel 为 `0.0.1+dtk2610.torch2130.2612141107.g87391f`。归档脚本以 `PYTHONPATH` 同时加载 Adapter `window_ab` 和插件 `hy4_1221_gate_high_shared_fp8`。两仓改动文件对应 [Adapter `465c791`](https://github.com/kahakuka/adapter-das/commit/465c791f45c263728e2c70e2704919fd5d09c543) 和 [插件 `13e6aae`](https://github.com/kahakuka/vllm-plugin-das/commit/13e6aaeef0752f4e7c1752640a62fadb9d4cf1eb)。

`start_p.sh` 配置 49,152 batch tokens、3,072 行 MegaMoE 和 192 MiB Indexer，启用 `HCU_VLLM_HY4_IHC_VENDOR`、`HCU_VLLM_HY4_GATED_OUTPUT_QUANT`、`HCU_VLLM_HY4_GATE_OVERLAP`、`HCU_VLLM_HY4_STRIDED_MROPE`、`HCU_VLLM_HY4_REUSE_MLA_OUTPUT`、`HCU_VLLM_HY4_SHARE_QUERY_INT8` 和 `HCU_VLLM_HY4_FUSED_INDEXER_FP8`，DFly 使用 5 个草稿 token。

归档的 `start_p.sh` 和 `serve_p.sh` 一起向 worker 传入以下开关。独立复现时，Vendor iHC 需要 iHC launch，门控子优化需要 Dense Fusion 和门控量化，Indexer 工作区去重有独立开关。

```bash
export VLLM_HCU_USE_CUSTOM_OPS=1
export HCU_VLLM_HY4_IHC_LAUNCH=1 HCU_VLLM_HY4_IHC_VENDOR=1
export HCU_VLLM_HY4_DENSE_FUSION=1 HCU_VLLM_HY4_GATED_OUTPUT_QUANT=1
export HCU_VLLM_HY4_GATE_OVERLAP=1 HCU_VLLM_HY4_REUSE_MLA_OUTPUT=1
export HCU_VLLM_HY4_STRIDED_MROPE=1 HCU_VLLM_HY4_SHARE_QUERY_INT8=1
export HCU_VLLM_HY4_FUSED_INDEXER_FP8=1
export VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=192
```

```bash
# 当前目录为 1218_1/best_tpm 归档。
sha256sum -c logs/inputs.sha256 && sha256sum -c logs/archive.sha256 && bash start_p.sh
# P 的 /health 返回成功后运行。
bash run_token_ids.sh --dataset datasets/hy4official_410.jsonl \
  --num-prompts 400 --offset 10 --warmup-prompts 10 --unique-suffix-markers \
  --label "tpm_repro_$(date +%Y%m%d_%H%M%S)" 23
python3 stop.py p
```

`runs/dfly_1221_gate_high_shared_fp8_verify_c23/summary.json` 记录历史最佳轮。400 条请求全部完成，零失败、零抢占，实际 3.3478 RPS，平均 TTFT 6,732.90 ms，总吞吐 408,806.02 tok/s。确认轮 `reconfirm_c23` 为 3.3103 RPS、平均 TTFT 6,810.77 ms。上述性能数字来自 review 修复前的归档。

## Review 回归

两仓联合通过 172 项 CPU 用例。多块回归通过弱引用确认下一次打分时 Core 仍持有上一块 logits，并覆盖两个实际请求分别尝试合并的情况。gfx938 选定套件通过 7 项。

在 gfx938 上用 LightOp FP8 打分与原生 Top-K 对照连续两块 `384 × 131072` logits。修复前的直通路径和修复后的分块压紧路径，PyTorch 记录的增量峰值分别为 384 MiB 和 320 MiB。带非零起点的逐行 Top-K 索引集合一致，返回顺序有差异。

修复后的两仓在同一台 16 卡节点按上述并发 23、预热 10 条、正式 400 条的口径复测了一轮。400 条全部完成，零失败、零抢占。全轮 RPS 为 **2.7123**，脚本报告的稳态 RPS 为 **3.2663**，平均 TTFT 为 **8,342.60 ms**，总吞吐为 **331,203.81 tok/s**。原始摘要和服务日志保存在 `1218_1/pr_review_725_399_cbae6982ae`。该轮未达到 3.3 RPS 和平均 TTFT 7 秒的目标。

```bash
HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=-1 VLLM_PLUGINS=__disabled__ \
  PYTHONPATH="$PWD/adapter_extension/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 -m pytest -q -k 'not cuda' \
  tests/vllm033/test_hy4_ihc_vendor_policy.py \
  tests/vllm033/test_hy4_indexer_workspace.py \
  tests/vllm033/test_hy4_megamoe.py \
  tests/vllm033/test_hy4_standard_indexer_workspace_cpu.py \
  tests/vllm033/test_hy4_standalone_gate_flags.py
```

在 gfx938 环境中去掉 `HIP_VISIBLE_DEVICES=-1`，运行 `test_hy4_standalone_gate_flags.py` 和 `gfx938/test_hy4_gated_output.py`。前者覆盖四种 overlap/reuse 组合，并在 1,024 行时执行实际辅助流路径，对照 Top-K 和门控 INT8 输出。

### 不等长 PCP 续算回归

三个请求的结束长度均为 122,112 tokens，本轮分别调度 512、3,072 和 3,072 tokens。测试使用 vLLM 0.33 的 PCP16 rank 0 分段和原生 Indexer metadata，并用弱引用跟踪上一块 logits 在下一次分配时的存活量。此轮共 174 项 CPU 用例通过。

| Core 分块预算 | 显存预留总量 | 原生 metadata 峰值 | 修复后峰值 | 修复后逐行 Top-K 集合 |
| --- | ---: | ---: | ---: | --- |
| 128 MiB | 256 MiB | 88.72 MiB | 180.00 MiB | 一致 |
| 192 MiB | 320 MiB | 277.63 MiB | 277.63 MiB | 一致 |

峰值取自 gfx938 的 PyTorch 分配统计。192 MiB 配置在绕过峰值检查时达到 335.80 MiB，修复后退回原生 metadata。128 MiB 配置仍可使用通过预算检查的去重。本轮验证覆盖算子显存和 Top-K，整机吞吐记录沿用上述历史轮次。
