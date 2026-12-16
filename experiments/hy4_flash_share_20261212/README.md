# HY4 Flash P/D 临时参考代码，2026-12-12

用途：给其他节点参考本次已运行的适配，不是正式统一交付包，也不代表全局最优。
默认源码树是 **P：PCP8 + EP8 + MegaMoE**，基于 `c2d859ac`。
D 和 P03 的精确版本保存在同一分支的提交历史中，通过下面的脚本取出。
两个明确标注的 `ours` 合并只用于保留快照可达性，**没有把不同运行时融合成一套代码**。
不要将默认 P 树直接当作所有 D 方案的已测版本；不要对本分支做浅克隆。

## 获取与安装

```bash
git clone --single-branch --branch tmp/hy4-flash-pd-megamoe-20261212 \
  https://github.com/cumtchw/vllm-plugin-das.git hy4-flash-reference
cd hy4-flash-reference
python3 experiments/hy4_flash_share_20261212/prepare_role.py --check
python3 experiments/hy4_flash_share_20261212/prepare_role.py p-megamoe ../hy4-p-megamoe
python3 experiments/hy4_flash_share_20261212/prepare_role.py d-dp8-ep8 ../hy4-d-dp8-ep8
```

在 P、D **各自独立的容器或 Python 环境**安装相应角色；不能在同一个环境轮流 editable 安装后同时启动两种角色。

```bash
# P 环境，路径以容器内挂载为准
python3 -m pip install --no-deps --no-build-isolation -e /path/to/hy4-p-megamoe/adapter_extension
# D 环境
python3 -m pip install --no-deps --no-build-isolation -e /path/to/hy4-d-dp8-ep8/adapter_extension
```

脚本不安装包、不启动服务、不覆盖已有目录。全部角色及关键启动参数见 [roles.json](roles.json)。
其中参数对象是参考值，**不是完整的一键启动 spec**；本地网络、模型配置和共享 Engram 仍须准备。

| 角色 | 源码版本 | 验证状态 |
|---|---|---|
| P：PCP8 + EP8 + MegaMoE | `c2d859ac` | 原生 PD、HE32=32/32、两档 C1/8/32 已测；不是所有点都更快 |
| D14：TP1 DP8 EP8，低延迟 | `767d8e21` | 原生 PD、HE32=32/32、六点已测 |
| D07：TP2 DP4 EP8，低延迟 | `531dffd0` | 修正 LL 容量预算后 HE32=32/32，六点已测 |
| D09：TP4 DP2，无 EP | `3b96beeb` | 当前已测 D 首选，保留 Graph + DFly5 |
| P03：TP2 DP4 EP8，高吞吐 | `ffec41ee` | 修复 Graph 输出生命周期；本轮原生 PD、HE32=32/32，完整性能仍在测试 |
| P：PCP8 或 TP4 PCP2，无 EP | `7ce382c0` | AITER 路径，原生 PD、HE32 和两档六点已测 |

本次负载为 61440/6144、256000/1280，APC85%。这些状态只对应本次固定环境和样本，
不能替代同事新节点上的编译、功能、精度与性能验证。没有上传模型、请求数据、密码或 wheel 二进制。

## 软件与硬件依赖

- 实测平台是 BW1000/gfx936/80CU，单侧八卡；不是任意 AMD/NVIDIA 或其他 CU 配置的通用支持。
- Python 3.12，DTK2610，Torch `2.13.0+dtk2610.2612041716.g00a6d0`。
- Core vLLM `0.33.0+dtk2610.torch2130.2612071457.g3e7a4f`，匹配的 `adapter-das`、AITER、Mooncake/RDMA。
- Core `_C_stable_libtorch.abi3.so` 实测 SHA256：`c1f845b150a9ff05560e4e815d36934e131f92e5bdced055f00bfbeaafdbfff5`。
- DeepEP wheel：`deep_ep_shca-1.1.1+dtk2610.torch2130.2612081001.ga6e619-cp312-cp312-linux_x86_64.whl`。
- P MegaMoE 的 deepgemm 必须是 `2.1.0+dtk2610.torch2130.2612111218.g1b0abc`；当前入口会检查精确版本和 native 符号。
  不要装 `torch2110` 版本，不要让 pip 自动替换 Torch。匹配 wheel 由同事从授权包源获取。
- 新节点需先验证驱动兼容 DTK2610，并实跑 INT8 量化等 native 算子；旧驱动曾导致 `no kernel image`。
- AITER MoE CSV 在 `aiter/moe_c_configs/tuned_moe_c_w4a8_channel.csv`，不是旧的 `aiter/configs/` 路径。

PCP 还依赖本仓库的五个 **Core Python 文件 backport**：
[patch](../hy4_flash_pcp_20261209/core033_pcp_global_write.patch)、
[原始说明](../hy4_flash_pcp_20261209/README.md)。原始说明是当时的准备记录，最新模型验证状态以上表为准。
在独立 Core 副本中先核对原版本并执行 `git apply --check`；不匹配时停止、核对，不使用 `--reject` 强行应用。
不要覆盖现有服务的 site-packages。此 Python backport 不要求替换已记录的 Core `.so`。

## 必须一起带上的运行条件

所有参考路径均使用原生 V2 runner、BF16、compressed-tensors W4A8、FP8 DS MLA KV、
FLASHMLA_SPARSE、APC、Engram CPU offload、text-only 和原生 Mooncake PD。
保留 checkpoint 的真实结构和量化配置；从模型自己的 config 创建独立 `--hf-config-path`，
只应用 `roles.json` 中的 `hf_text_config` 开关。如果是嵌套模型，开关设置在 `text_config` 内。
不要把同事的模型改名、改变几何参数或把 HT/LL 两个开关同时打开。

共同环境参考：

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export VLLM_USE_V2_MODEL_RUNNER=1 HCU_ADAPTER_HOST=vllm
export VLLM_HCU_USE_CUSTOM_OPS=1 HCU_AITER_AR=1
export AITER_AR_MAX_SIZE_MB=8 AITER_AR_SMALL_MESSAGE=off
export HCU_HY4_FLASH_EXPERIMENTAL_PD=1
export HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD=1
export OMP_NUM_THREADS=8
```

再叠加对应角色的 `environment`，不能只设置 MegaMoE 的一个开关。
每台分别设置实际可达的 `VLLM_HOST_IP` 和独立的 `VLLM_MOONCAKE_BOOTSTRAP_PORT`，
选择本机 RDMA device，避免 HTTP、master、DP-RPC 和 bootstrap 端口冲突。
模型服务只绑定可信网络，不将开发/诊断 RPC 暴露到外网。

共同命令参数参考：

```text
vllm serve /model --served-model-name hy4-flash-int4-w4a8
--dtype bfloat16 --pipeline-parallel-size 1 --max-model-len 262144
--gpu-memory-utilization 0.85 --kv-cache-memory-bytes 17179869184
--kv-cache-dtype fp8_ds_mla --attention-backend FLASHMLA_SPARSE
--enable-prefix-caching --language-model-only --limit-mm-per-prompt '{"image":0,"video":0}'
--generation-config vllm --reasoning-parser hy_v4
--kernel-config '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}'
--hf-config-path /path/to/prepared/config
```

叠加角色参数、端口和 `--additional-config`，保留其 Graph、capacity 和 DFly 配置。
`max-num-seqs` 是每 DP 的值，不是整节点总上限。D07 的 LL capacity=384 与调度预算=96
不能混为同一个值，这是此前修复的重要条件。D14 capacity=64。
本次长上下文 D09 后续还测了每卡 24GiB KV；16/24GiB 对照不可当作只改变拓扑的 A/B。

`--kv-transfer-config` 使用 `MooncakeConnector`，P 为 `kv_producer`，D 为 `kv_consumer`，
`kv_connector_extra_config` 指定 `mooncake_protocol=rdma`、实际 device 和 `num_workers=2`。
PCP P 必须额外指定 `kv_connector_module_path=hcu_vllm_das.hy4_pcp_mooncake`；
其他角色使用各自已测的 native connector，不把 PCP 模块机械复制过去。
完整联测还需兼容的 Mooncake 路由/proxy、两侧网络和缓存预热，不是仅起两个 HTTP 服务就算 PD 通过。

## PCP8 P / DP8 D 的共享 Engram owner

这两种 TP1 路径实测用了共享 owner，避免八个进程各自复制完整主存表。
owner 与对应 vLLM 服务必须在同一容器或同一个可见 socket/IPC 环境下，使用相同 Unix 用户和 checkpoint。
在该角色环境的一个终端执行，并等到输出 `phase=ready`：

```bash
RUN_ID=$(python3 -c 'import secrets; print(secrets.token_hex(16))')
OWNER_DIR=$(mktemp -d /tmp/hy4-share.XXXXXXXX)
chmod 700 "$OWNER_DIR"
printf 'run_id=%s socket=%s/owner.sock\n' "$RUN_ID" "$OWNER_DIR"
python3 -m hcu_vllm_das.models.hy_v4_flash.shared_engram \
  --model /model --socket "$OWNER_DIR/owner.sock" --run-id "$RUN_ID"
```

在另一个终端，把刚打印的实际值加入该角色的 `--additional-config`：
`"hyv4_flash_engram_shared":{"socket":"/tmp/实际目录/owner.sock","run_id":"实际32位十六进制值"}`。
保留现有其他键；不要直接复制历史实验的 socket 或 run_id，不要多开 owner。
owner 在服务启动/加载期间保持存活。主存、memlock、NUMA、共享存储和设备访问权限也要核对。

## 代码入口与验证

### 完整 PD 联测代理

补充提供本次实测使用的 [PD proxy](pd_proxy/serve_official_pd_proxy.py) 和固定的官方源码，
不依赖原实验目录、节点 SSH 或控制脚本。官方源码保持原样，提交和 SHA256 见
[来源说明](pd_proxy/upstream_pd_5f1df80d/PROVENANCE.md)。封装仅增加 `/health` 和 `/v1/models`；
它不替代两侧 Mooncake KV connector，也不修复模型或算子正确性。

在能访问两侧服务的独立环境中准备 `fastapi`、`httpx`、`uvicorn`，先检查 CLI：

```bash
python3 experiments/hy4_flash_share_20261212/pd_proxy/serve_official_pd_proxy.py --help
```

填写本次节点的地址和端口后启动，例如：

```bash
export P_URL=http://P_HOST:P_HTTP_PORT
export D_URL=http://D_HOST:D_HTTP_PORT
export P_BOOTSTRAP_PORT=18621
python3 experiments/hy4_flash_share_20261212/pd_proxy/serve_official_pd_proxy.py \
  --host 127.0.0.1 --port 8000 \
  --prefill "$P_URL" "$P_BOOTSTRAP_PORT" --decode "$D_URL"
```

`P_BOOTSTRAP_PORT` 必须与实际 P 服务设置一致，不是 P 的 HTTP 端口。
客户端访问 proxy 的 `/v1/completions` 或 `/v1/chat/completions`；`/health` 会检查 bootstrap
和两侧服务的健康状态，但不表示精度、性能或 KV 传输验收通过。
多实例可重复指定 `--prefill`/`--decode`；该固定版本采用轮转分发，不是容量感知的动态配平器。
代理在启动时缓存 P 的 engine ID，P 重载后也须刷新代理；HTTP 健康检查不能发现旧 ID。
可选诊断开关 `HY4_PD_PROXY_DISABLE_KEEPALIVE=1` 使用新 HTTP 连接，
`HY4_PD_PROXY_GUARD_PREFILL=1` 在 D 开始返回数据前传播 P 的 HTTP 失败，避免空等 KV 超时。
这些开关不重试正式请求；`hy4_pd_proxy_prefill_transport_failures_total` 记录 P 端传输异常。
仅在可信网络使用；默认本机绑定，不含身份认证、TLS、限流和生产安全加固。

### 模型适配入口

P MegaMoE：`adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/` 下的
`megamoe_runtime.py`、`megamoe_w4a8.py`、`pcp_ep_ht_runtime.py`、`ht_prefill_graph.py`、
`hy4_pcp_mooncake` 对应模块及 `shared_engram.py`；通用 provider 在 `adapter_extension/src/hcu_vllm_das/moe/`。
D EP：在对应角色 worktree 查看 `deepep1536_runtime.py`、`deepep1536_w4a8_moe.py`、
`ep_dfly_graph.py` 和 `pd_runtime.py`，不要只复制一个 kernel 文件。

原实验的 worker-extension-cls 用于核对 group、Graph、源码哈希，包含原节点绝对路径，未作为可移植入口发布。
这些只读检查不是启用 MegaMoE 的开关；新节点必须自行验证实际后端与八卡进程组，不能仅看启动命令。
先运行 native 算子 smoke、短生成、原生 PD，再按约定做 HE32、预热和两档 C1/8/32。
首次 JIT/编译/Graph 捕获不进入正式稳态计时，性能与 profile 分开。
本分支只是方便参考已验证实现，不承诺换环境后无需排障，也未预先认定 PCP8 EP8 一定优于无 EP。
