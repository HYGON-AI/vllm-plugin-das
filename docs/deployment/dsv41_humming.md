# DeepSeek V4.1 Flash 1214 的可选 Humming 后端

默认模式为 `auto`。部署本版 vllm-plugin-das 后，未安装 Humming 的镜像可以沿用原有启动命令和原生依赖。需要加速时，向所有 worker 提供兼容的 Humming HIP 包、其编译依赖或可复用的缓存，重启服务。框架不会自动下载任何库。

## 复现实测版本

原有五个投影与 MegaMoE 测试使用内部 GitLab 项目 `wanghl6/humming-das` 的源码快照 `49a027c92a4d2bdd47ceadf5a19dd4913e0d1d55`。有访问权限的用户可以从该项目的 Clone 菜单复制仓库 URL，设置 `HUMMING_REPO_URL` 后按下列命令检出。无访问权限时，请向该库维护者申请对应版本。公开仓库 `HYGON-AI/humming-das` 的 `7f35fe4` 缺少 `humming.jit.hip.has_symbol` 和 `humming.ops.hip_megamoe`，该版本在 auto 模式下会回退到原生。

```bash
git clone "${HUMMING_REPO_URL:?set HUMMING_REPO_URL}" humming-1214
git -C humming-1214 checkout --detach d18a937ab0fd413b250381a0f2752458b83696c6
export PYTHONPATH="$PWD/humming-1214${PYTHONPATH:+:$PYTHONPATH}"
export HUMMING_TUNE_MODEL=deepseek-v4.1-flash
unset HUMMING_TUNE_CONFIG
```

在各 worker 的实际 Python 环境中、启动模型前执行下列检查。前两项导入检查 Python 接口，后续探测还会检查调用签名、查询布局并加载或编译 HIP 符号，需要能访问目标设备。请核对打印的模块路径，避免加载其他安装版本。

```bash
python3 - <<'PY'
import torch
from humming.jit import hip
from humming.ops import hip_megamoe
from hcu_vllm_das.dsv41.humming_backend import probe_mega, probe_projections
from hcu_vllm_das.dsv41.humming_extra import _probe, check_engram_abi

print(hip.__file__, hip_megamoe.__file__)
if not callable(getattr(hip, "has_symbol", None)):
    raise ImportError("Humming HIP backend requires humming.jit.hip.has_symbol")
probe_projections()
_probe()
check_engram_abi()
probe_mega(torch.device("cuda", torch.cuda.current_device()))
print("Humming W16A16, W8A8 and MegaMoE probes passed")
PY
```

## 启动选项

| 启动环境变量 | 行为 |
| --- | --- |
| `HCU_DSV41_HUMMING=auto` 或未设置 | 优先使用支持的 Humming 算子，缺包、接口不匹配或设备不支持时沿用原生实现 |
| `HCU_DSV41_HUMMING=native` | 所有路径均走原生，跳过 Humming 导入和编译探测 |
| `HCU_DSV41_HUMMING=humming` | 要求目标后端加载成功，缺库或探测失败时报错，便于排查配置 |

`VLLM_HCU_USE_CUSTOM_OPS=0` 优先级最高，强制使用原生实现。允许自定义算子时，只有 `HCU_DSV41_HUMMING=auto` 或未设置时才读取 `HCU_DSV41_HUMMING_PROJECTIONS` 和 `HCU_DSV41_HUMMING_MEGAMOE`。两个分组均接受 `auto`、`native`、`humming`。全局设为 `native` 或 `humming` 时会覆盖这两个分组。例如，全局为 `humming` 时，单独设置 `HCU_DSV41_HUMMING_PROJECTIONS=native` 不会关闭 Humming 投影。所有 EP 进程应使用相同配置。

```bash
# 仅启用 MegaMoE 的自动选择，所有投影均保持原生
export HCU_DSV41_HUMMING=auto
export HCU_DSV41_HUMMING_PROJECTIONS=native
export HCU_DSV41_HUMMING_MEGAMOE=auto
```

投影组先检查模型是否为 40 层，且启用 SWA bounded replay 后恰有前 20 层处理完整批次。关闭回放或布局不符时，`auto` 保留全部原生投影，`humming` 在 EP 组内统一报错。两种模式都不会探测或打包投影。显式设置 WQ-B 也无法绕过此检查。

布局满足要求后，`HCU_DSV41_PREFILL_HUMMING_WQB` 仅控制主 WQ-B。未设置与 `run` 等价，使用满足条件的 Humming 输出。`0` 关闭主 WQ-B，`check` 对照 BF16 位模式并返回原生结果。其他四类投影独立判断。要恢复全部默认行为，清除 HCU_DSV41_HUMMING、其分组和 EXTRA 变量及旧 WQ-B 覆盖配置。修改后重启 worker。

## 额外投影的自动选择

不设置任何 Humming 环境变量时，以下四项默认参与自动选择。缺包或接口不兼容时保留对应的原生实现，已安装的投影仍按行数和布局逐次判断。切换代码或配置后重启所有 worker。单卡复核使用 Humming `d18a937ab0fd413b250381a0f2752458b83696c6`。

| `HCU_DSV41_HUMMING_EXTRA` | 行为 |
|---|---|
| 未设置或 `all` | 四项均参与投影组的后端选择 |
| `none` 或显式空字符串 | 只关闭这四项，保留原有五个投影和 MegaMoE 的配置 |
| 逗号分隔的名称，如 `router,compressor` | 只选择列出的额外投影 |

投影组仍遵循全局和分组开关。显式使用严格模式 `humming` 时，默认也要求这四项的依赖可用。只验证原有投影时，请同时设置 `HCU_DSV41_HUMMING_EXTRA=none`。

若设置 `VLLM_HCU_DSV41_COMPRESSOR_PREFILL=1`，或 `HCU_DISABLE_OPS` 包含 `vllm_compressor_gemm`，加载时即排除 Humming 的 Compressor KV+Score 和 Single KV。`auto` 模式跳过这四份权重的打包，每卡可少占约 35 MiB，Router 和 Engram 仍独立选择。严格模式下若选中了冲突的投影，加载会报错并指出对应开关。只需另外两项时，可设置 `HCU_DSV41_HUMMING_EXTRA=router,engram`。

| 名称 | 层号（从 0 开始） | 本地输入行数 M | 操作 |
|---|---|---|---|
| `router` | 0–19 | 2817–4112，排除 2944、3072、3200 | 384×5120 BF16→FP32，沿用 GateLinear 的返回协议、偏置处理和 TopK |
| `compressor` | 2、8、14 | 1665–4112，排除 1836 | 1024×5120 BF16→FP32，沿用 WQ-A、Indexer 和 KV 写入 |
| `single_kv` | 20 | 2049–4096 | 512×5120 BF16→FP32，仅替换边界层非回放的 KV 投影 |
| `engram` | 1、14 | 49–128、257–640、769–897、4032–4112 | 25600×6144 W8A8→BF16，保留查表、跨卡交换和动态量化 |

区间包含两端，按本次调用的单卡行数判断。区间取代原来的离散测点。例如 Router 的 3072 行、单 KV 的 8192 行和 Engram 的 1024 行现在走原生。仅保留至少 32 个连续通过的行数。单卡筛选要求测试输出逐位一致、各层中位数均更快、平均耗时降低至少 3%，且至少 5/6 的配对计时胜出。Compressor 的重复计算还发现原生输出自身存在波动，相关点已排除。

BF16 使用 W16A16 调度 22。Engram 使用 W8A8 调度 51、11、19。全开时各卡额外常驻打包权重约 410 MiB，其中 Engram 300 MiB、Router 75 MiB、两个 Compressor 合计 35 MiB，不含打包时的临时张量和工作区。检查每卡 KV 容量和各投影首次命中日志。新增投影沿用全局及投影组的原生、自动和严格模式。自动模式下缺少 W16A16 能力不影响 W8A8，已有权重继续提供原生路径。运行中内核错误和非法输出会直接报错。

这四项允许命中前缀缓存，也支持未完成的首个分块及后续分块。仅在运行器确认整批为预填充并建立页计划时，按各卡实际输入行数和张量布局判断。续算计划的 `transport_only` 标记不影响逐行投影。无计划、捕图、压缩器回放及未列出的行数继续走原生。这四项沿用上表各自的行数区间。

自动模式下未安装对应的 Humming 接口，或者运行时行数和布局不符合要求时，各投影沿用原先的调用路径。

- Router 调用保存的 `GateLinear.forward`。本次 PCP8 环境使用 `torch.mm` 输出 FP32。
- 双投影和单 KV 继续按 LayerSplit 的原生逻辑分派。小批次满足条件时可用 Triton Split-K。默认 `split_n` 路径在 N=1024、M≥832 且显存等条件允许时将输出列拆成两半，执行两次 `torch.mm` 再拼接。单 KV 的 N=512，常规路径为一次 `torch.mm`。显式选择其他 Compressor 后端时保留对应实现。
- Engram WKV 调用保存的量化层 `apply`。单测环境的动态 INT8 量化使用 LightOp，矩阵乘根据适配器和形状选择 HIP、hipBLASLt 等后端。

单卡数据来自真实权重与合成激活。八卡性能测试已确认四项在无缓存和前缀缓存场景都有命中。部署时还应核对路由选择、压缩缓存和模型输出。

## 适用条件与回退边界

- PCP8 W4A8 目标模型在构造各层前通过 EP 的 CPU 组核对后端。全局设为 `humming`，或全局为 `auto` 且 `HCU_DSV41_HUMMING_MEGAMOE=humming` 时，必须设置 `moe_backend=deep_gemm_mega_moe`。若使用普通 `deep_gemm`，所有进程都会报告所需后端和实际后端。MegaMoE 生效模式为 `auto` 或 `native` 时仍可使用普通 DeepGEMM。该检查不影响 PCP1 的 DSpark 草稿模型。
- 本次覆盖 1214 Channel INT4 W4A8 的 Eager、TP1、PCP8、LayerSplit Mooncake 生产端，目标硬件为 gfx938、64 CU。加载前检查 Python 接口和 HIP 动态库符号。原生 DeepGEMM 仍为必需依赖。
- 原有五个 W8A8 投影在 40 层中仅注册处理完整批次的前 20 层，Indexer 覆盖第 2、8、14 层。有 LayerSplit 页计划时，完整且无缓存前缀的冷请求沿用各投影原有阈值。前缀缓存命中、未完成的首个分块及续算（含 `transport_only`）仅在本卡输入行数 **2048～4096（含两端）** 时允许使用 Humming。即使指定 `humming`，无页计划、行数不符合对应条件、回放、捕图或输入不匹配时仍调用原实现。打包副本最多额外占用约 2290 MiB/卡，请留意 KV 容量。
- MegaMoE 针对 EP8、448 个物理专家、Top-6、hidden 5120、intermediate 2304。8 卡先通过 CPU 组交换能力检查结果，随后在提交权重前再次统一检查打包结果。自动模式下，可恢复的打包失败使该层全组回退到 DeepGEMM。遇到未预期的校验异常（如 AssertionError、AttributeError），全组在投票后统一报错。保留框架路由、共享专家、外层缩放及 DSpark。Humming 使用容量 4096 的 PrefillPlan，空行也参与集合通信。
- 各投影在模型级加载回调中打包，此时各层 CT 后处理和 MegaMoE 初始化均已完成。PCP8 的所有 EP 进程共同汇总一次投影错误，包括未安装 Humming、关闭投影或没有命中任何层的进程。自动模式遇到投影打包 OOM 或不兼容的返回布局时，仅该投影保留原生实现。严格模式下的打包失败和未预期异常会使全组报错。日志会标明 rank、层号和投影名。
- 投影和 MegaMoE 给打包函数传入独立的连续权重副本。MegaMoE 的缩放系数也单独复制，避免打包或校验函数原地修改后污染原生回退。加载期间需要额外的临时显存。
- 启动日志中 Humming projections installed 表示已安装的投影数，hit 表示投影已实际调用。Humming MegaMoE ready 表示已选中 Humming，native DeepGEMM 或 pack fallback 表示原生路径。分布式配置冲突、原始权重损坏、IPC 初始化开始后的错误和执行中故障会抛出。请用 native 重启排查，避免单卡在通信中途切换后端。

## MegaMoE 不均匀分片

上述 Humming 版本的 `HummingMegaMoEPrefillPlan.forward` 按全组行数上限分块，每块最多 4096 行。有批次描述时使用 `global_max_tokens`，没有描述时由 plan 归约各卡行数取最大值。两个长度为 16383 和 16385 的完整请求可以产生一张卡 4082 行、其余七张卡各 4098 行的分布。

| 本卡有效行数 | 第一轮处理行数（上限 4096） | 第二轮处理行数（上限 2） |
| --- | ---: | ---: |
| 4098 | 4096 | 2 |
| 4082 | 4082 | 0 |
| 0（空回放） | 0 | 0 |

在全组上限为 4098 时，上表三种情况均进入两轮。不要按本卡行数提前退出。回归用例 `test_humming_plan_splits_uneven_pcp8` 调用该版本的实际 Python 分块代码，用 meta 张量检查输入、路由和输出的切片长度与偏移，替换了 IPC 和单块设备计算。

## 投影行数下限

每次调用按本卡二维输入张量的第一维 M 判断，包含下限。请求总长度、并发数和所有卡合计的 token 数都不能代替 M。下表中的 K 是第二维，仍需完全匹配。

| 投影 | 完整冷请求最小 M | K | 输入 |
| --- | ---: | ---: | --- |
| 主 WQ-B | 512 | 1280 | BF16 |
| WO-B | 1024 | 8192 | BF16 |
| 共享专家 Gate+Up | 1024 | 5120 | BF16 |
| 共享专家 Down | 1024 | 2304 | INT8 和形状为 (M, 1) 的 FP32 缩放系数 |
| Indexer WQ-B | 2048 | 1280 | BF16 |

Down 只在共享专家已绑定融合 SwiGLU 预量化且该入口仍生效时打包。设置 `HCU_DSV41_SHARED_EXPERT_INT8_FUSION=0`、缺少 LightOp 融合算子或绑定被跳过时，`auto` 和 `humming` 均跳过 Down，其他投影独立判断。按 20 层 INT8 权重形状估算，每卡可少保留 20 × 2304 × 5120 字节，即 225 MiB 打包副本。

PCP8 分片不均时，本卡行数可能超过 4096。仅当 Down 已成功绑定 Humming 且当前批次满足完整、无缓存前缀的预填充条件时，才允许该路径超过 4096 行。未绑定、捕图或其他不满足条件的超长批次仍调用原始 MLP。这个判断不改变 MegaMoE 的容量。

WO-B 和 Gate+Up 在 1537 至 1792 行（含两端）保留原生路径，单卡抽测时两种 Humming 调度在这个区间内都较慢。无需将行数填充到 2 的幂。主 WQ-B 使用 Humming 自动调度。其余投影在满足条件且 M ≤ 1152 时使用自动调度，超过 1152 行后，Gate+Up 使用调度 35，其他三项使用调度 34。首次命中日志记录实际 M。行数判断仅影响这五个投影，MegaMoE 的选择逻辑独立。

## 检查方式

在具有 vLLM、HCU Adapter、torch 和 pytest 的测试镜像中，从插件仓库根目录执行以下 CPU 测试。

```bash
PYTHONPATH="$PWD/adapter_extension/src:$PYTHONPATH" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python3 -B -m pytest -q --noconftest -p no:cacheprovider \
  tests/vllm033/test_humming_backend.py tests/vllm033/test_humming_megamoe_cpu.py \
  tests/vllm033/test_humming_extra.py tests/vllm033/test_tra173_v3_layer_split_compressor_cpu.py \
  tests/vllm033/test_prefill_bindings.py tests/vllm033/test_prefill_humming_wqb.py \
  tests/vllm033/test_shared_act_quant_dispatch.py::test_humming_down_skips_unbound_fusion \
  tests/vllm033/test_shared_act_quant_dispatch.py::test_humming_down_from_shared_forward \
  tests/vllm033/test_shared_act_quant_dispatch.py::test_shared_int8_row_gate \
  tests/vllm033/test_shared_act_quant_dispatch.py::test_shared_int8_binding_preserves_existing_scope
```

只有将 `RUN_HUMMING_PREFILL_PLAN` 设为 `1` 才会启用依赖真实 Humming 的 6 个分块用例。未设置或取值为 `0`、`false` 等其他值时，portable CI 在收集前排除该文件，直接运行 pytest 也不会收集这 6 项。MegaMoE 加载和回退测试仍会运行。安装兼容的 Humming 后，可单独执行以下命令。

```bash
RUN_HUMMING_PREFILL_PLAN=1 PYTHONPATH="$PWD/adapter_extension/src:$PYTHONPATH" \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q --noconftest -p no:cacheprovider \
  tests/vllm033/test_humming_prefill_plan.py
```

在已安装 Humming 的 CI 镜像中，设置 `RUN_HUMMING_PREFILL_PLAN=1` 可将这 6 项加入 `python -I tools/run_v033_ci.py --tier portable`。该命令会清除 `PYTHONPATH`，需确保镜像里的 Python 可直接导入 Humming。启用后缺少模块或接口不兼容会使测试失败。所有 portable 测试仍要求零跳过。

CPU 测试用模拟的设备属性和 EP 通信覆盖分支。实际八卡运行时要复核每卡日志、KV 容量和输出。
