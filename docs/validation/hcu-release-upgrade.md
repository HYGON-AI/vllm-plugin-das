# 海光 HCU 的 vLLM 升级与验收

## 首次升级 PR 的 CPU 检查

向 v0.36.0 提交 PR 时，hcu-pr-source-v036.yml 在 GitHub 托管的 Linux 机器上
检查用例选择、源码链接、打包和 Mooncake 代理。上游版本直接读取插件的
VLLM_UPSTREAM_COMMIT。即使默认分支尚无本版本的设备调度器，也能核对 PR
提交的源码。工作流仅有仓库读取权限。设备任务仍由 hcu-pr-ci-v036.yml
完成授权和镜像选择。单独列出 CPU、设备和模型结果，未运行的任务保留未验证状态。

## 组件边界

| 组件 | 负责范围 | 升级时的检查 |
| --- | --- | --- |
| vLLM Core | CLI、模型注册协议、调度、图执行和标准后端 | 锁定官方提交，记录 HCU 构建与该提交的差异 |
| Adapter | 硬件能力、公共算子、包接口差异、运行时计数 | 验证总开关、原生回退、显式选择和实际命中 |
| Plugin | 模型配置、缺失架构、量化与并行策略 | 先检查上游所有权，已有实现时不覆盖，部分注册冲突时停止 |
| CI | 选择对应版本的测试，分别产出安装、功能、精度和性能结果 | 用同一组提交和 wheel 复验，禁止将跳过、缺卡和未运行作为通过 |

模型只能声明需要的能力。公共组件根据官方配置、卡型、数据类型、布局和本地接口选择
后端。不同模型共享算子选择逻辑。原生实现达到同等精度和功能后删除对应的兼容层，
保留覆盖原失效条件的回归测试。

## 升级顺序

1. 对齐发布映射、目标提交、镜像、工作流、选择器、测试目录和 runner。历史验收记录保留原路径。
2. 先执行源码与打包契约。安装配对 wheel 后运行 CPU 和 HCU 单测，对比上游 L1.5 行为。
3. 使用空闲卡并行验证单节点模型，优先默认图模式，单列 eager 限制。记录权重格式、
   KV 格式、注意力、MoE、通信和实际执行证据。模型权重 FP8 仅在 gfx938 验收。
4. PD 分离要求独立对照、外部 KV、实际传输、RDMA 计数及草稿宽度。HumanEval 32
   单列逐题结果。切换版本、权重或服务参数后重新验证，不沿用上一轮的结论。

以下多卡命令仅在专用的两卡或八卡 gfx938 作业中执行。每个进程都必须产生有效报告。

```bash
python -I tools/run_v036_ci.py --tier gfx938-cp2 --junit cp2.xml
python -I tools/run_v036_ci.py --tier gfx938-dp8 --junit dp8.xml
python -I tools/run_v036_ci.py --tier ct-fp8-ep8 --junit ct-fp8-ep8.xml
```

CP2 的五项检查覆盖两个设备方向和三种混卡输入。DP8 每个 rank 必须实际运行
`test_flash_decode_dp8_transport`。CT Channel FP8 的 `test_ct_fp8_ep8` 在八张空闲
gfx938 上使用合成权重，1、4、17 个 token 共用一次打包。每个 rank 对比换输入后的
本地图回放和 eager，再在图外执行真实归约，按未分片的 FP32 量化和反量化结果验收。
整模型服务和 MTP 仍需分别实测。

### 多卡 CI 的调度与复核

有独占多卡池时，管理员可将仓库变量 `HCU_CI_MULTI_RUNNERS` 配置为下列结构。
示例中的池名需换成真实的 runner 标签，八卡示例还需支持 DeepEP。不同卡数使用不同池。

```json
[
  {"pool":"example-gfx938-eight","tiers":["ct-fp8-ep8","ct-int8-ep8","ct-w4a8-ep8","gfx938-dp8","w4a8-megamoe-ep8"]},
  {"pool":"example-gfx936-eight","tiers":["ct-int8-ep8","ct-w4a8-ep8","w4a8-megamoe-ep8"]},
  {"pool":"example-gfx938-two","tiers":["gfx938-cp2"]}
]
```

只有 main 推送或不带 PR 编号的 main 手动运行且选中设备测试时才调度。
每项作业复用本次单卡任务解析出的镜像摘要，并校验可见卡数和架构。
未配置时保留原有单卡流程，多卡实测记为未验证。已选择的多卡任务失败、跳过或取消
都会使总检查失败。八卡作业必须取得全部 rank 的报告才能发布汇总 XML。
启动器异常或报告损坏时，检查对应 artifact 中本轮保留的分 rank XML。

普通 CT W4A8 通过本地 AITER 运行。下列按需任务要求八张空闲的同型号 HCU，
卡型由已安装 Adapter 的 `AITER_MOE_ARCHES` 确认。每个 rank 运行 `test_ct_w4a8_ep8`，
两次换输入后对照图回放和 eager。本地分片和归约后总输出的相对均方根误差均不得超过
3%。总参考输出的均方根不得低于 0.001，分片下限按该分片路由权重与全体路由权重的
L2 范数之比缩放。每个分片都必须有有效路由。长预填充仍由单卡测试单独覆盖。

```bash
python -I tools/run_v036_ci.py --tier ct-w4a8-ep8 --junit ct-w4a8-ep8.xml
```

MegaMoE 另在独占的八张同型号 gfx936 或 gfx938 上执行

```bash
python -I tools/run_v036_ci.py --tier w4a8-megamoe-ep8 --junit ep8.xml
```

MegaMoE EP8 每个 rank 必须运行 `test_w4a8_megamoe_ep8`。每项八卡任务分别检查 0–7 号
rank 的报告名、模块、用例名和计数。漏项、重复、跳过、失败和误选其他测试都会导致
任务失败。保留退出码和报告。每个八卡任务算一次分布式测试，整模型 PD 另行验收。

## 0.36 的分层复验命令

先激活包含配套 Core 和 Adapter wheel 的 Python 3.12 环境。在 Plugin 仓库根目录执行。
设置 `VLLM_TARGET_ROOT` 为官方提交 `770a0d5eab903ce8c34f7fd24334cb190dabae94` 的检出目录。
卸载、安装和数据加载都只操作本次作业的环境。各个安装测试会重新安装 Plugin，
分开执行时应使用独立环境。

```bash
python -m pip install fastapi httpx
python -m pytest -q tests/ci/test_v036*.py
export HY4_PD_PROXY_PATH="$VLLM_TARGET_ROOT/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
python -I tools/run_v036_ci.py --tier source --junit source.xml
python -I tools/run_v036_ci.py --tier portable --portable-workers 4 --junit portable.xml
```

源码 CI 使用同一个官方提交的 Mooncake 代理。通过 ASGI 与 HTTPX 模拟上下游，
分别核对流式与非流式的请求 ID、思考配置、工具参数、多模态字段和生成上限。
真实双机另外核对 RDMA、外部 KV 和每条响应。

portable 默认单进程，最多四进程。按文件分组，保留类及模块级 fixture 的作用域。
对照串行报告时逐个比较用例名和数量，另外统计 pytest 子测试。某个分组退出异常、
跳过、报告缺失、损坏或为空时整层失败。涉及设备的参数用例单独交给设备层。
RSIbox 热切换另需 RSIBOX_ROOT、RSIBOX_LIVELAB 和对应旧版源码 VLLM_HCU_BASE_ROOT。
外部资产缺失时，记录未执行的项目。在 CI 日志中保留外部依赖列表。

在各自卡型的独立作业里选择对应命令。gfx936 也可像仓库工作流那样使用
`--parallel-portable-junit portable.xml` 与设备测试共享同一次安装。

```bash
# gfx936
python -I tools/run_v036_ci.py --tier device --junit gfx936.xml
# gfx938
python -I tools/run_v036_ci.py --tier device-gfx938 --junit gfx938.xml
```

### 多卡并行执行设备测试

先核对分配范围和显存占用。下面的命令分别假设 gfx936 作业独占四张卡、
gfx938 作业独占八张卡。把 `--device-workers` 改成分配给当前作业的空闲卡数，
上限为 8。默认仍是单进程。每个进程只看到一张卡，CP2、DP8、EP8 等跨卡
通信需另外调度。不要同时在同一组卡上跑推理服务。

```bash
# gfx936 四卡与 CPU 合同测试共享一次安装
python -I tools/run_v036_ci.py --tier device --device-workers 4 \
  --junit gfx936.xml --parallel-portable-junit portable.xml --portable-workers 4

# gfx938 八卡，包含可选的本地模型测试
DSV41_W4A8_CHECKPOINT=/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8 \
RUN_HCU_HY4_IHC_GPU=1 HY4_TEST_MODEL_DIR=/llm-models-qua/Hy4-Channel-INT4-w4a8 \
python -I tools/run_v036_ci.py --tier device-gfx938 --device-workers 8 --junit gfx938.xml
```

由容器分配可见卡时不需要再指定卡号。已有的 HIP、CUDA 掩码须为连续的数字
序列，两者同时存在时必须一致。保留外层调度器的限制。遇到无法映射的掩码时，
让调度器只分配一张可见卡再用单进程，或申请连续卡组并行。默认单进程会保留全部
可见卡，部分设备测试要求仅一张可见卡。每个分片使用独立缓存。合并 JUnit 前核对
实际收集的参数化用例与报告中的名称和数量。对失败模块先在独立进程中复现，
修复后重跑整层。记录外部模型路径和实际执行的可选测试。

### 真机结果如何判定

| 验收对象 | 必须区分的证据 |
| --- | --- |
| 正常加载 | 记录包路径、权重格式、总显存与每卡权重占用。冷启动、热启动和预加载分开计时。 |
| 注意力、GEMM、MoE | 核对配置值、实际实现、命中和回退。变更输入重放图，比较输出和原生实现。 |
| 思考与工具 | API 的工具参数类型、函数名和停止原因单独计分。推理模型另核对思考 token。 |
| 精度 | 使用配套 Adapter 的 [EvalScope 操作说明](https://github.com/HYGON-AI/adapter-das/blob/release/vllm_v0.36.0/docs/frameworks/vllm-ci-gates.md)。固定 HumanEval 0–31、权重、种子和采样配置。每次保存全量逐题结果。 |
| Mooncake | P 和 D 各八卡。先比较独立参考，再取 32 题的指标增量。分列重试、接收失败、过期、外部 KV、字节数、草稿宽度与接受数。 |

使用 [Step-5 官方示例](https://huggingface.co/stepfun-ai/Step-5-Preview) 中的
`--reasoning-parser step5 --enable-auto-tool-choice --tool-call-parser step5`。
[GLM-5.4 的 vLLM 路径](https://recipes.vllm.ai/zai-org/GLM-5.4) 使用
`--reasoning-parser glm47 --enable-auto-tool-choice --tool-call-parser glm47`。
先检查本地 chat_template.jinja。若已默认选择 max 并保留历史思考，无需再次设置。
混合量化和显存预算由本地权重决定。Hy4-preview 的 MTP3 与正式版的 DFly5 分列，
各自验证，不将预览版的投机配置带入正式版。

## GLM-5.4 兼容层

采用 [上游 #77252](https://github.com/vllm-project/vllm/pull/77252)
的 435c10a3342b406cb34aee128e2fd6b84c445cd4 作为 HCU DSA 路径参考，
对照 [上游 #77220](https://github.com/vllm-project/vllm/pull/77220)
的 f7cfc345b990792972fa1fbde2c08fbc2e52ae18 核对模型结构。
上游代码按 Apache-2.0 许可引入，保留原文件署名。通过平台入口复用 Core 已有的 DSA 类，
将双区稀疏注意力封装在 GLM Loop 内。检查门控、共享权重、量化排除层和 MTP 的物理层号。
配置验证与真实权重推理分别验收。上游原生支持时先撤掉注册和 MTP 兼容入口。
