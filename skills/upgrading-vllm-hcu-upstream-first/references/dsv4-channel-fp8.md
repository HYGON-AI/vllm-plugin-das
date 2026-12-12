# DeepSeek-V4-Flash-0731 Channel-FP8：本地验证与待完成对照

## 当前 Core 零修改组合的提交记录

2026-12-12，原命令新服务在13:44 ready，主/草稿 FULL Graph 完成。
思考解析、结构化工具调用、prefix 冷热标识符一致和投机探针通过。
完整164题隔离评分结果为157/164，Single-sample Pass@1=95.7317073171%。
七题思考耗尽30000-token预算，无最终代码：/32、/76、/116、/127、/130、/134、/145。
所有失败保留，不修答案、不重采样、不提高预算。生成/服务协调退出1由输出错误触发，
不能写成评测退出0，也不能仅据此认定服务运行期崩溃。

本次依照用户提交授权交付代码审核分支，不宣称已完成同协议v0.28精度对照或全部发布门禁。
此前含Core补丁的157/164、六题截断属于另一轮，不能冒充本次结果。
当前三仓在生成前后的内容哈希一致，提交的Python实现/测试与本次评测快照一致；
仅补充Skill文档、特性拆分说明。Core工作树保持干净。

冻结基线：Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`，
Adapter `d83d04a7acae9f640575aa5546894620dc2366f8`，
Plugin `9ff7c4f6b2140e0c97cec7c578aec6b849afd9c8`。
组合CPU回归252 passed、380 subtests passed、4 skipped；另有首批特性中间态37项CPU通过。
C4独立数值与变输入Graph16组通过；不能代替长上下文或整模性能结论。

## 历史失败与候选迭代记录

2026-12-12更新：用户要求Core零修改，精度按同协议28基线对照验收。
此前Core差量已撤销并归档；新双仓组合115项CPU回归通过。
扩展回归190 passed、375 subtests passed；4项需要ROCm设备的既有context-KV用例在CPU环境跳过，
不能计为GPU通过。独立C4数值与变输入Graph为16组通过。
13:09开始的原命令启动未ready，13:16在Core原生UVA固定主存分配处OOM退出。
13:19确认本任务进程退出、八卡显存归零；随后其他任务占卡，28基线暂未启动。
当时该轮服务尚未通过，因此未提交；后续当前组合结果以本页开头的新记录为准。
对齐目标分支`9ff7c4f`并补epoch-zero版本准入后，组合CPU回归252 passed、
380 subtests passed、4 skipped；私有wheel的379个Adapter、350个Plugin Python文件
逐字节归属检查通过。28安装态旧包`vllm_hcu g52c7bf`在DSpark草稿
`fused_wqa_wkv.weight_scale_inv`加载处KeyError，未ready；不能据此伪造基线分数。
本页后文第七、八次服务及157/164是此前含Core差量版本的历史证据，不能冒充当前结果。

生产代码位于 `adapter_extension`。本模型不是 V4.1、INT8 或 W4A8。
保留用户 `deepep_auto` / `deep_gemm`、KV E4M3、DP8/EP、DSpark7/probabilistic、
prefix、默认 async/Graph 和 `max-model-len=-1`；不能换参数宣称完成。

| 旧来源 | 本次候选实现 |
| --- | --- |
| `1228d9e6c37ab883d8c2e30f072c9bc9cdcabe0e`、`2434b9b64c6dddeb654122e3c0882a5a0147922f` | `moe/deepep_auto.py` 复用完整 HT/LL modular kernel、共同 native buffer，迁移逐容量 RDMA hint 防溢出 |
| `7a0e4e84ece0f5a5509c314296a0b7e48fb20d42` | `quantization/dsv4_scale_loader.py` 用限定 pid/module 的 ContextVar 暴露 lookup alias，不替换实例方法、不重复注册 Parameter |
| `2f876dd5d5961cd240b4f4f8d6f0eb045967429b`（#405） | auto共用buffer时，每forward首个LL dispatch先清理；显式传入真实top-k6，不沿用native默认8；清理操作必须进入FULL graph |
| 目标已有 Channel-FP8 HT/LL | `quantization/dsv4_channel_fp8.py` 仅接 float-quantized channel8/token8 CT；Linear 及模型算法继续由 Core 拥有 |

`dsv4_activation` lazy 注册主/草稿模型和 manager，compile factor 绑定实现身份。
Adapter经官方`get_device_communicator_cls`接入Plugin自有communicator。
Plugin在进程内扩展已核对Pydantic字段并重建schema，保留所有官方后端；
Adapter提供独立C4委托算子，Core源码、平台身份、原函数和全局metadata均不写回。
当前只交付双仓差量，固定Core版本仍须随验证记录，不需要另提Core补丁。

## 易错接口

- Core 会暂时把 DSpark 配置规范为 `deepseek_mtp/DeepSeekV4MTPModel`；
  quantization selector 必须保持同一 Channel-FP8 身份。
- 草稿只用私有 AG-RS 配置、借用原 DP/EP groups，不能修改 target communicator。
- Core V2 FULL capture 不提供 legacy 的 uniform descriptor；公共 forward context
  会构造 `uniform=False` 的默认描述。只有已核对的 V2 decode-only FULL 策略可以
  用实际输入行数选择 LL；普通 FULL/未知策略仍拒绝，不能靠猜小 batch 判定 decode。
  V2 外层管理 FULL capture 时，内部 runtime mode 刻意设为 NONE，不能据此走 HT。
  Plugin经Adapter runner factory提供V2子类，私有manager factory用ContextVar发布
  warmup/capture的真实descriptor；FULL两阶段都走LL，普通NONE/PIECEWISE走HT。
  不修改Core ForwardContext或manager类，跨rank mode/padding仍由Core同步。
  不能全局改 capture predicate 或把普通小 batch 当 decode；compile factor 也绑定
  Core capture/context 两个源文件。
- 不因最终 hint 为正而跳过逐容量检查；大于2GiB本身不是溢出。
- HT会弄脏LL共享缓冲；每forward每buffer清理一次，不能只在Python上跟踪上一次
  模式，因为Graph replay不执行Python。清理与dispatch必须匹配capacity/hidden/
  experts/top-k；缺少显式num_topk的native ABI拒绝。固定LL的既有owner行为不变。
- auto的LL独立量化配置必须显式设置`is_scale_swizzled=False`，与HT相同；
  Core `FusedMoEQuantConfig.make`默认True不适用于本Channel-FP8 token scale布局。
  真实构建回归同时检查两套delegate的scale存储身份、非swizzle布局及clamp10。
- 不把两套 pack 的 shape 一致当作共享 storage 的依据。本候选仍分别持有 HT/LL 权重，
  显存峰值及 transport/Graph 需整模验证。

## 已有证据与剩余门禁

2026-12-12 nmz10 开发 overlay：当前 Plugin 相关 CPU108项通过（含 wheel 边界、
capture intent与cleanup调用契约；native外部接口在CPU中使用替身，不是传输数值）；
真实单卡 FP8 GEMM/activation8项通过，六项 GEMM 包含变输入 Graph。
C4 组件49项通过，不能代替 DP8 服务和模型精度。

首次原命令服务在部分 rank 的 pinned-host 分配 OOM，独立八卡 pinned/RCCL
探针未复现。旧 V41 AG-RS replay 为1/3，两项因旧 fixture 缺 model/workspace 失败；
原始失败保留，不能宣称全量回归通过。第三次服务已在全部8 rank加载主/草稿模型，
每rank78.15GiB，但FULL捕获因NONE误走HT而停在native intranode_dispatch；已主动停止
并释放八卡。修复capture intent、共享buffer清理及独立LL非swizzle量化配置后，
第七次原参数服务完成主模型48桶与DSpark45桶FULL Graph，HTTP200生成
`1+1 equals **2**.`；launcher退出0，八卡显存回到2MiB。实际Graph policy由
Core因模型无piecewise子模块而自动解析为FULL_DECODE_ONLY，未修改用户命令。
本轮组合五组CPU92项通过，选择集合与历史108项不同，不相加计数。
证据位于模型工程`run/serve-20261212_031321-112853/`，使用源码Python和现有native，
无LD_PRELOAD，曾为确认长耗时Graph instantiate取一次gdb栈。
第八次无LD_PRELOAD/无gdb再次启动成功，主/草稿FULL Graph完成，169个chat请求均HTTP200，
没有ERROR/Traceback。实测thinking解析391、结构化get_weather(Beijing)，长前缀重复请求
准确返回标识符，聚合cache hit增6144；DSpark探针记录70次草稿/490草稿tokens、接受228。
指标与HumanEval并发，不作单请求精确归因。

完整HumanEval164题已隔离评分：157/164，pass@1=95.73%，temperature0/top_p1/seed42、
max_tokens30000、并发8、每题1样本、reasoning_effort=low。
1/47/91/127/130/145六题思考耗尽预算、无最终content，116答案失败，全部计入分母。
原始预测未修改、没有重试；工具早期摘要漏记length的错误已通过原响应审计揭示，
最终报告正确记录6题截断。评测退出1表示输出错误，不是服务崩溃；八卡均已释放至2MiB。
证据：工程`run/accuracy-20261212_033726-275806/generation/report.json`及`response-audit.json`。
历史间歇性pinned-host OOM仍未定位；用户已要求按同协议28基线的差值验收，
尚无该基线实测分数，不能宣称精度验收通过，也不另设绝对95%门槛。
独立安装态、极限长上下文和发布门禁仍未闭环。

同日补充双仓wheel的离线构建、私有venv安装及源码归属检查：Plugin的344个
Python文件、Adapter的379个Python文件与构建输入逐字节一致；安装包只发布一个
V4 extension入口，加载spec不提前导入Torch/vLLM/SGLang，Adapter注册桥可用。
证据：工程`run/release-wheels-20261212_123500/report.json`。
全部GPU隐藏，未替换共享环境；使用`--no-deps`并复用系统依赖，不是native构建、
依赖解析或安装态服务验证，不改变精度和完整安装态门禁结论。


## 当前启动命令与评测复现

保留用户命令。工程仅增加localhost、8218端口、default_model服务名及
离线权重映射；不降低KV精度、不关闭prefix/Graph/async/DSpark或缩小原并发。

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200
vllm serve hygon/DeepSeek-V4-Flash-0731-Channel-FP8-w8a8 \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.85 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tokenizer-mode deepseek_v4 \
  --all2all-backend deepep_auto \
  --moe-backend deep_gemm \
  --kv-cache-dtype fp8_e4m3 \
  --block-size 256 \
  --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --max-model-len -1
```

评测为完整164题、每题一份回答，batch8、seed42、temperature0、top_p1、
max_tokens30000、reasoning_effort=low，保留原EvalScope1.15.1代码提取/评分语义。
生成只采集响应；代码执行必须在nmz10宿主调用现有隔离Docker评分入口，
无网络、非root、只读rootfs、无GPU挂载、限制CPU/内存/PID，单题4秒。
先设置VLLM_SERVICE_RUN为对应服务目录，再执行原nuhup-acc.sh --foreground；
之后执行tool/score_humaneval_docker.sh和tool/aggregate_humaneval.py。
生成退出1也须保留全部164份样本并如实评分，不删除截断题。

工程根目录：
`/public/home/gaofang/gf_proj/vllm033-update/vllm033-DeepSeek-V4-Flash-0731-Channel-FP8-w8a8`。

- 服务与功能：`run/serve-20261212_133330-297544/`。
- 本次完整评分：`run/accuracy-20261212_134427-376949/generation/report.json`。
- 组合CPU：`run/core-zero-20261212/cpu-integrated-upstream.log`。
- C4设备：`run/core-zero-20261212/c4-numeric-graph-2.json`。
- 原始失败、七题截断、历史OOM及28草稿scale加载失败均保留。
- 评分报告SHA256：`2ad23d9c0f2a8420e80c4f22e9c2faefd3d10972578f6d953e0f1feeb4b5c790`。
- 生成后源码清单SHA256：`13777b9605e24f34ebdd5df4a65df3c43a027a6053ee7feb5e1d3c2fa366347f`。

验证使用开发源码overlay及已有native库。私有wheel打包/安装归属检查已通过，
不冒称native重编译、独立安装态起服务或依赖解析通过。自动适配1M上下文不等于
实测1M边界。未证明其他硬件/拓扑或整模型性能提升。回退须在新进程撤销配套特性，
不得在线替换manager、草稿通信器或权重布局。本次实现与整理使用AI辅助。
