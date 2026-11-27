# Kimi K3.1 四项优化：实现、生效条件与关闭方式

本文对应 `perf/kimik31-decode-metadata-boltops` 分支，按实现提交
`34f626af24ade8c4d3093c783524d636c70b66b2` 核对。四项优化均已合入，
各自开关默认开启；实际调用还需要满足下文的输入、模型及依赖条件。

## 开关速查

| 优化 | 默认设置 | 单独关闭 |
| --- | --- | --- |
| Decode metadata 融合、动态 batch 编译复用 | `VLLM_HCU_K3_FUSED_DECODE_METADATA=1` | `VLLM_HCU_K3_FUSED_DECODE_METADATA=0` |
| KDA recurrent 使用 BoltOPs | `VLLM_HCU_K3_KDA_RECURRENT_BACKEND=boltops` | `VLLM_HCU_K3_KDA_RECURRENT_BACKEND=native` |
| RMSNorm/SiTU 与 INT8 量化融合 | `VLLM_HCU_K3_FUSED_ACT_QUANT=1` | `VLLM_HCU_K3_FUSED_ACT_QUANT=0` |
| SP 本地只读 view | `VLLM_HCU_K3_SP_LOCAL_VIEWS=1` | `VLLM_HCU_K3_SP_LOCAL_VIEWS=0` |

所有开关应在 worker 启动前设置，并传给每个 worker。修改后需要重启 worker，
使 patch 安装和 CUDA Graph 重新捕获；修改进程环境不会改写已经捕获的 graph。
数值开关统一使用 `1` / `0`，recurrent 后端使用 `boltops` / `native`。

一次关闭这四项：

```sh
export VLLM_HCU_K3_FUSED_DECODE_METADATA=0
export VLLM_HCU_K3_KDA_RECURRENT_BACKEND=native
export VLLM_HCU_K3_FUSED_ACT_QUANT=0
export VLLM_HCU_K3_SP_LOCAL_VIEWS=0
# 在这些环境变量下重新启动所有 worker。
```

四项还共同受 `VLLM_HCU_USE_CUSTOM_OPS` 控制，该总开关默认开启。
设置 `VLLM_HCU_USE_CUSTOM_OPS=0` 会同时关闭其他 HCU 自定义算子；
仅对比这四项时，应使用上表的独立开关。

## 1. Decode metadata 融合、动态 batch 编译复用

### 实现方式

原 metadata builder 通过多次 PyTorch 索引、序列生成、复制和填充，准备
speculative decode 的状态索引及辅助信息。新路径用一次 Triton launch，
直接更新 builder 已有的五组缓冲区：

- `spec_state_indices_tensor`：按状态页表生成各请求的 speculative state 索引。
- `spec_sequence_masks`：有效请求掩码。
- `spec_query_start_loc`：各请求的 query 偏移。
- `num_accepted_tokens`：接受 token 数。
- `spec_token_indx`：本次有效 token 索引。

状态页起点为 `max((seq_len - 1) // block_size, 0)`，再逐列读取 block table。
缓冲区地址保持不变，padding 值和未触及尾部沿用原语义，供已捕获的模型 graph 使用。
metadata 在模型 graph replay 前刷新；若 builder 在 capture 期间被调用，则走原路径。

动态 batch 复用通过将 `ROWS`、`ACTIVE`、`TOKENS` 标为运行时参数，
并设置 `do_not_specialize` 实现。launch 的 `BLOCK` 由 builder 的最大容量和
`num_spec + 1` 固定，当前 batch 通过 mask 限定读写范围。因此相同静态配置下，
请求数从 16 降到 1 可以复用同一个已编译 kernel。每次调用仍生成新 metadata；
模型、静态布局或容量改变时仍可能产生新的编译版本。

### 生效条件

- 独立开关和 custom-op 总开关开启，`common_prefix_len == 0`。
  builder 调用没有未知关键字参数，额外位置参数不超过三个。
- builder 已启用 speculative decode 和 FULL CUDA Graph，
  `mamba_cache_mode == "align"`，且
  `kv_cache_spec.num_speculative_blocks == builder.num_spec`。
- batch 由有效 speculative decode 请求前缀和可选的尾部 padding 组成。
  有效前缀的 draft 数非负、合计大于零，尾部 draft 数为负；
  有效请求 query 长度在 `1..num_spec+1`，padding 请求长度为零。
- CPU draft counts 为长度 `R` 的一维张量，CPU query offsets 为长度 `R+1`
  的一维张量且从零开始。`R >= 1`，请求数和 query token 总数均不超过
  `decode_cudagraph_max_bs`。
- block table 位于 GPU，类型为 INT32。accepted counts、seq lengths、
  GPU query offsets 也位于 GPU，均为一维且步长为 1；accepted counts
  非空、长度等于请求数。
- 当前 stream 不处于 CUDA Graph capture。

不满足上述条件时调用原 builder，包括混合 prefill/decode、没有有效 draft、
非零公共前缀、非 FULL graph 或不支持的 metadata 布局。

### 关闭方式

```sh
export VLLM_HCU_K3_FUSED_DECODE_METADATA=0
```

同时关闭融合 staging 和该 kernel 的动态 batch 编译复用，恢复原 metadata 构造路径。

实现入口：[builder 接入](../vllm_hcu/patch/worker/op_opt/patch_kimi_k3_cpu_metadata.py)、
[条件检查与 Triton kernel](../vllm_hcu/patch/worker/op_opt/_kimi_k3_decode_metadata.py)。
验证与历史测量：[metadata / BoltOPs 说明](kimi_k31_decode_metadata_boltops.md)。

## 2. KDA recurrent 使用 BoltOPs

### 实现方式

在 Kimi KDA 的 `fused_recurrent_kda` 调用外安装适配器，满足条件时调用
`boltops.fla.kda.fused_recurrent_kda`。复用现有 BF16 输入、FP32 state pool
和输出缓冲区，显式传入 `null_state_index=0`，保持空状态槽、speculative state
索引和 accepted-token 语义。

收益来自更换 recurrent provider 的 kernel 实现和执行配置。原生实现已经融合 gate
计算，本项没有新增一层 gate 融合。BoltOPs 作为外部依赖使用，没有复制其实现到仓库。

### 生效条件

- 安装 patch 时，后端选择为 `boltops` 且 custom-op 总开关开启。
  BoltOPs 必须可导入，函数签名及默认参数必须与适配器要求一致，
  包括支持 `null_state_index=0`。
- 每次调用时 custom-op 总开关仍开启；`q` 位于 GPU、类型 BF16、为四维，
  形状为 `(1, T, 24, 128)`。
- `initial_state` 为 FP32；`ssm_state_indices` 为二维。
- `num_accepted_tokens`、`out`、`dt_bias` 均非空，且 `fuse_gate` 不是 `False`。
  `None` 会传给 provider，沿用其默认行为。
- 请求数 `cu_seqlens.numel() - 1` 在 `1..16`。其他参数仍须满足 provider 本身的 ABI。

这些形状对应已验证的 TP4 decode 场景；适配器本身按输入判断，没有额外强制 TP4、
固定层数或 gfx938 的判断。逐调用条件不满足时走原 recurrent 函数。
BoltOPs 缺失或接口不兼容会在安装时明确报错；provider 执行异常也不会被吞掉后重跑原函数。
验证采用数值容差比较，不保证与原生实现逐 bit 相等。

### 关闭方式

```sh
export VLLM_HCU_K3_KDA_RECURRENT_BACKEND=native
```

重启后使用原生 recurrent，实现安装阶段跳过 BoltOPs provider 加载。
此开关不能用 `0` 关闭；除 `native`、`boltops` 外的取值会报错。

实现入口：[provider 安装与逐调用选择](../vllm_hcu/patch/worker/op_opt/_kimi_k3_recurrent.py)、
[KDA patch 接入](../vllm_hcu/patch/worker/op_opt/patch_kimi_k3_kda_reference_paths.py)。
验证与历史测量：[metadata / BoltOPs 说明](kimi_k31_decode_metadata_boltops.md)。

## 3. RMSNorm/SiTU 与 INT8 量化融合

### 实现方式

将产生 BF16 activation 的 RMSNorm/SiTU 与后续逐 token 对称 INT8 量化一起计算，
直接生成 `(int8_activation, fp32_scale)`，通过 `_forward_with_hcu_quanted`
交给现有 INT8 linear，省去单独的量化和重复量化。scale 基于每行 absmax / 127，
保留原 BF16 producer 的舍入边界及 INT8 的舍入规则。

- RMSNorm：一次融合 launch 完成 norm、统计和量化；gate/indexer 等消费者
  仍需 BF16 输出时保留该输出，仅需要 INT8 pair 时省去对应 BF16 写回。
- SiTU：优化实现保留两次 launch，先计算 activation 与局部 absmax，
  再归约全局 absmax 并分块量化，仍有必要的中间结果。
  通用回退融合 kernel 使用自身的一次 launch，不能把所有 SiTU 路径都描述成单 kernel。
- KDA mixed QKV projection、MLA/latent linear 接收预量化 pair，避免再次量化。
- MoE routed/shared 分支在同一次调用内借用同一 source pair。`ContextVar` scope
  持有强引用，以 Tensor 对象身份及可用的版本计数校验，正常返回和异常均清理 scope。
  inference tensor 无版本计数时，仅在已适配的只读消费者间使用。
- SP forward 同样传递 prepared pair；进入 MoE 时保留源 Tensor 对象，
  避免无必要的 `.view()` 使对象身份校验失效。

pair 不跨 step 缓存，也不按 storage 地址复用。本项不调整共享专家的通信窗口或 stream 调度。

### 生效条件

**共同条件：**

- `VLLM_HCU_K3_FUSED_ACT_QUANT=1`、`VLLM_HCU_USE_CUSTOM_OPS=1`、
  `VLLM_HCU_USE_FUSED_RMS_QUANT=1`；三者均默认开启。
- 当前不处于 `torch.compile` tracing/compiling。
- producer 输入位于 GPU，为 BF16 二维张量、非空 batch，宽度在 `1..16384`，
  最内维步长为 1。
- 需要接收 pair 的 linear 提供 `_forward_with_hcu_quanted`，
  `quant_method.supports_quanted_inputs()` 返回真，权重为 INT8，
  `return_bias`、`input_is_parallel` 为真（属性缺省按真处理）。

**RMSNorm 分支：**

- 类型名为 `RMSNorm` 或 `HcuRMSNorm`，没有 `variance_size_override`，带权重；
  epsilon 为有限正数，权重为同设备的一维连续 BF16/FP32 张量，长度等于输入宽度。
- `HcuRMSNorm` 的 dispatch 名为 `forward_hip`、`forward_native`、
  `forward_cuda` 或 `forward_oot`。
- 若使用原生 HIP custom RMS 且宽度至少 64，需要按该原生实现的运算顺序融合：
  权重须为 BF16，宽度限于 `1536 / 3584 / 6144 / 7168`，并匹配下表的
  LightOp 版本和 gfx938。其他已支持的 norm dispatch 可以走通用融合实现。
- KDA prepared-input 分支还需要 attention 支持 `_hcu_accepts_kda_quanted`、
  projection 为 mixed KDA、合并的 `_hcu_fused_qkv` 已构建，且
  `VLLM_HCU_K3_KDA_FUSED_INPROJ=1`（默认开启）。

**SiTU 与 MoE 分支：**

- 激活类型名为 `SituAndMul`，`beta` 为有限正数；`linear_beta` 为 `None`
  或有限正数；down projection 输入宽度在 `1..16384`，且能消费 pair。
- gate/up GEMM 输出必须为连续的 `(rows, 2 * width)` 张量。
  执行 GEMM 前能识别的不支持输入会回退；执行后若输出形状漂移则报错，避免重复执行 GEMM。
- routed/shared 共用 pair 还需要已适配的 MoE runner、匹配的 routed input
  transform、支持 pair 的 routed/shared INT8 linear，以及匹配的输入宽度。

**优化版向量化/分块 kernel 的额外依赖：**

| 项目 | 当前实现要求 |
| --- | --- |
| GPU 架构 | `gfx938` |
| LightOp | `0.6.0+dtk2604.torch2110.2609301833.g9d6ed8` |
| Triton | `3.6.0+dtk2604.torch2110.2610081825.gf5f0a4` |
| BoltOPs | `0.1.0+dtk2604.torch2110.2610081830.gc0f3c9` |

上表限制优化版 RMS/SiTU kernel；不代表四项优化都要求这些固定版本。
版本或架构不满足时，按 producer/layout 条件选择通用融合实现或保留原 producer。

### 关闭方式

```sh
export VLLM_HCU_K3_FUSED_ACT_QUANT=0
```

关闭本次新增的 producer 融合与 pair 借用路径。仓库原有的其他 fused RMS/quant
路径仍由各自策略控制。若还要关闭更广范围的 fused-input 路径，可以设置
`VLLM_HCU_USE_FUSED_RMS_QUANT=0`，但它的影响范围大于本项。

实现入口：[条件检查、pair 生命周期与通用 kernel](../vllm_hcu/patch/worker/op_opt/_kimi_k3_activation_quant.py)、
[优化版 kernel](../vllm_hcu/patch/worker/op_opt/_kimi_k3_activation_quant_kernels.py)、
[mixed KDA 消费者](../vllm_hcu/model_executor/layers/kimi_k3_mixed_precision.py)。
验证与历史测量：[activation/quant 说明](kimi_k31_activation_quant.md)。

## 4. SP 本地只读 view

### 实现方式

在已有 SP-MoE 路径中，总 token 行数为 `N`、TP size 为 `P`，每个 rank 的窗口为：

```text
shard = ceil(N / P)
start = tp_rank * shard
window = [start, start + shard)
```

当窗口全部是真实行时，对 prefix 和 block residual 使用 `narrow(0, start, shard)`
获得只读 view，去掉索引生成、比较/转换/clamp、两组 `index_select` 复制及 padding
mask 乘法。view 共用原存储，不增加数据复制或 GPU kernel。

消费者支持独立的行/block stride，直接使用 view，不加 `.contiguous()`。
view 创建后对原 block residual 的更新仍可见；后续 prefix 加法产生新结果。
通信方式、padding 规则及已有共享专家策略保持原实现。

### 生效条件

- 已启用并成功进入现有 SP-MoE：`VLLM_HCU_K3_SP_MOE=1`，且模型/runner 满足
  该路径既有的兼容条件。**SP-MoE 本身默认关闭**；view 开关默认开启不会自动启用 SP-MoE。
- `VLLM_HCU_K3_SP_LOCAL_VIEWS=1` 且 custom-op 总开关开启。
- 当前不处于 `torch.compile` tracing/compiling；固定形状 CUDA Graph 可以使用 view。
- prefix 为 `(N, H)`，blocks 为 `(N, B, H)`，`N >= 1`；两者设备、dtype 相同，
  dtype 为 BF16 或 FP32，最内维步长均为 1。
- `tp_size >= 1`，rank 在合法范围，且 `start + shard <= N`。
  是否可用按 rank 判断，无需要求 `N` 整除 TP size。

窗口含 padding、空窗口或布局不支持时，该 rank 回到原 gather/mask 路径；
同一个 batch 中其他无 padding 的 rank 仍可使用 view。

### 关闭方式

```sh
export VLLM_HCU_K3_SP_LOCAL_VIEWS=0
```

恢复原索引、gather 与 mask 操作，保留 SP-MoE。
`VLLM_HCU_K3_SP_MOE=0` 会关闭整个 SP-MoE 路径，影响范围更大。

实现入口：[view 条件与切片](../vllm_hcu/patch/worker/op_opt/_kimi_k3_sp_views.py)、
[SP forward 接入及既有兼容检查](../vllm_hcu/patch/worker/op_opt/patch_kimi_k3_sp_moe.py)。
验证与历史测量：[SP local views 说明](kimi_k31_sp_local_views.md)。

## 验证范围

当前迁移分支最近一次 CPU 回归为 414 项通过，147 项硬件用例未运行，
另有 6 项已在迁移前父版本复现的基线失败被排除，详见各项验证说明。
迁移及本文整理均未使用 GPU。各项说明中的 GPU 数值/graph 验证及性能数据来自此前的
隔离实验，不能视作当前分支或新依赖版本上的新增 GPU 验证。
