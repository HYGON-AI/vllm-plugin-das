# HY4 独立 P 长输入吞吐优化

## 修改内容

| 文件 | 改动 |
|---|---|
| [`hy4_standard/attention.py`](../../adapter_extension/src/hcu_vllm_das/models/hy4_standard/attention.py) | 标准 HY4 独立 P 在 PCP16、同步 eager、BF16 等条件下，可启用已有的 Indexer prefill 工作区复用。保留对 Mooncake producer 的 connector 和角色检查。 |
| [`hy4_ihc_launch.py`](../../adapter_extension/src/hcu_vllm_das/hy4_ihc_launch.py) | 标准 HY4 VL 的纯文本独立 P 可在原有设备、张量和执行模式检查下调用 Adapter 提供的 BoltOps iHC。用 `HCU_VLLM_HY4_IHC_VENDOR=1` 启用，vendor 路径的最低行数为 378。 |
| [`hy4_megamoe_method.py`](../../adapter_extension/src/hcu_vllm_das/moe/hy4_megamoe_method.py) | W4A8 MegaMoE 的 hang-fix prefill 路径支持通过 `additional_config.hy4_megamoe_prefill_max_rows` 指定每卡缓冲上限，默认 2,560 行，配置范围为 64 到 4,096 且须为 64 的倍数。测试配置使用 3,072 行。 |

代码变更位于 `vllm-plugin-das`，复用现有 Adapter 和 vLLM Core 接口。R16 JSON 属于部署配置。在独立的 160 条标定请求上采集专家路由负载后的第 20 个引擎 step 生成新布局。按副本均匀分流估算，77 层的最忙卡与平均卡负载比的均值从 1.879 降到 1.002。正式测试沿用原 `best_p` 的 400 条请求。

## 测试脚本与复现

使用随 PR 提供的 `hy4-standalone-p-repro.zip`。包内的 `serve_p.sh`、`launch_126.py`、`stop.py`、`run_token_ids.sh`、`p_concurrency_sweep.py` 和 `bench_token_ids.py` 取自实际验收归档，`r16.json` 为最终布局。在原测试环境中，也可以从 `/home/shantf/hy4_test/xiabo/033/1216/best_p_optimized` 获取脚本和原始日志。

在配有兼容的 vLLM 0.33、HCU Adapter、BoltOps 和 DeepGEMM 的 16 卡 HCU 容器中执行。在其他节点复现时，按实际环境调整 `serve_p.sh` 的 P 节点 IP、RoCE 网卡、可见设备和模型路径，并让 `bench_token_ids.py` 使用同一模型路径。客户端需要 `aiohttp` 和 `transformers`。

```bash
# 当前目录为复现包解压目录。先设置 PLUGIN_REPO 指向本 PR 的仓库检出目录。
export PLUGIN_REPO=/path/to/vllm-plugin-das
mkdir -p logs runs datasets

# 可从验收归档复用评测集，或使用本地 pdbench kit 重新生成。
cp /home/shantf/hy4_test/xiabo/033/1216/best_p_optimized/datasets/hy4official_410.jsonl datasets/
# 重新生成时设置 PDBENCH_KIT=/path/to/inference_bench/pd_single/kit 后执行
# bash prepare_data.sh datasets/hy4official_410.jsonl

HCU_VLLM_HY4_IHC_VENDOR=1 \
  PYTHONPATH="$PLUGIN_REPO/adapter_extension/src${PYTHONPATH:+:$PYTHONPATH}" \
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

## 验证结果

三组 CPU 回归在本 PR 源码和 HCU 测试环境下通过，共 **103 项**。性能表来自先前保存的 16 卡实测归档，三处插件实现文件与本 PR 一致。下表的 15.30% 增益包含调度参数和新 R16 布局的共同效果。

| 配置 | 并发 | 成功 / 失败 | 平均 TTFT（ms） | P95 TTFT（ms） | PC 命中率 | 实际 RPS | 整机总吞吐（tok/s） | 抢占 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原 `best_p` | 18 | 400 / 0 | 6,492.88 | 7,331.34 | 94.9686% | 2.7324 | 333,660.94 | 0 |
| 优化配置，原 R16 | 20 | 400 / 0 | 6,789.02 | 8,274.54 | 94.9686% | 2.8967 | 353,728.45 | 0 |
| 优化配置，新 R16 第 1 轮 | 20 | 400 / 0 | 6,247.39 | 7,621.29 | 94.9686% | 3.1477 | 384,375.11 | 0 |
| 优化配置，新 R16 第 2 轮 | 20 | 400 / 0 | **6,240.71** | 7,584.25 | 94.9686% | **3.1504** | **384,704.44** | 0 |

两轮均满足实际 RPS ≥ 3 且平均 TTFT < 7,000 ms。确认轮单卡输入 TPM 为 1,442,630，单卡未命中输入 TPM 为 72,585，对应 1,500,000 和 77,000 门槛的达成率分别为 96.18% 和 94.27%。原、新 R16 布局的 24 条固定贪心输出 token 一致。

```bash
HCU_ADAPTER_HOST=none HIP_VISIBLE_DEVICES=-1 VLLM_PLUGINS=__disabled__ \
  PYTHONPATH="$PWD/adapter_extension/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 -m pytest -q \
  tests/vllm033/test_hy4_ihc_vendor_policy.py \
  tests/vllm033/test_hy4_megamoe.py \
  tests/vllm033/test_hy4_standard_indexer_workspace_cpu.py
```
