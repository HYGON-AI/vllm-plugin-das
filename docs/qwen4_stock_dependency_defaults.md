# Qwen4 插件默认配置与原生依赖

Qwen4 扩展在插件内提供运行默认值，启动脚本无需逐项导出 `HCU_QWEN4_*`。显式环境变量仍优先，影响模型绑定的开关进入 vLLM 普通/AOT 编译缓存标识。

- 保留 W8A8 小行数投影、共享专家量化、HC 投影、路由/双量化、QKV 卷积融合，以及精确贪心拒绝采样。
- QSA 默认恢复 fused prepare、定制 profile、预解码缓存、原装 head-pack、combo launch 合并，以及 0.33 草稿元数据原地更新。QK norm/RoPE/gate 开关也默认开启，但保留原平台和形状资格检查；不会强制调用不支持 HCU 的 CUDA 路径。
- vLLM 0.33 默认选择原装 `VLLM_GDN_DECODE_KERNEL=cuda`。符合插件 QKV/卷积融合条件的 GDN 层只在单个推测请求时使用融合 recurrence/norm，多请求使用原生非融合回退；`HCU_QWEN4_GDN_FUSED_MULTI_REQUEST=1` 可显式恢复多请求融合。此限制来自批量 smoke 对照，不代表已证明原生内核的普遍精度缺陷。
- 使用原模型内 learned MTP，当前验证配置为 2 个草稿 token。目标头保留 BF16 完整词表，草稿头使用私有 INT8 权重。认证贪心头限于已支持的 logits 处理条件，并核对首 32 次真实调用的区间、候选值与 argmax。
- 周期投机、词表裁剪、INT4 草稿头、额外共享专家 stream 和未保留试验项保持关闭。运行默认值还包括 V2 runner、MoE 无额外 padding、`HIP_GRAPH_ACCUMULATE_DISPATCH=0`。

## Attention 图边界与输出生命周期

QKV/卷积包装会读取当前 attention 元数据，因此作为 attention splitting op 注册，并沿用 vLLM 的 `eager_break_during_capture` 机制。输出在编译调用方分配并初始化为零，自定义 attention op 只原地写入输出、返回 None，显式声明 `mutates_args`；不从图边界内部返回新分配的输出缓冲区。Quant/BA 路径同样保留原生的零填充输出约定。

GDN 和 MoE 模型注册键使用稳定层名称，避免把进程内对象 ID 固化到 AOT 图。包装算子的 ABI 变更也更新编译策略版本，防止复用旧图。

## 保留的 0.33 兼容处理

原生 MTP AR prefill 只覆盖有效行，拒绝尾部可能保留旧输入和位置。插件仅在 Qwen4ExpMTP propose 入口从目标批次预填完整输入和位置，随后仍由原生准备函数覆盖有效移位输入、bonus token 与采样索引；目标验证和验收采样不变。

纯文本 QSA 使用逻辑 token 位置计算压缩组位置，不保存冗余的原始 K RoPE 坐标历史。原始 K 与压缩 K 按原规则更新，多模态继续保留真实坐标历史。这两项兼容处理各有原生 GPU 内核对照证据，不能单独宣称为 VMFault 的完整根因修复。

## 依赖与缓存容量

仅以源码接入插件及其自身 entry-point 元数据。vLLM、Torch、Triton、AITER、hcu-adapter 和依赖动态库均保留容器原版；不安装、替换或手工重编译依赖。QSA head-pack 只调用已安装的 vLLM 算子，不加载旧的外部 top-k 库。正常 Triton/torch.compile JIT 生成缓存属于运行过程。

QSA 预解码缓存将每个单元由 512 字节扩展到 1536 字节，额外表示计入调度器缓存规格。它用显存容量换取解码速度；相同 KV 字节预算下可容纳的 token 数会下降，大并发可能出现抢占。验证启动采用显存比例 0.9，不额外固定 KV 容量。

## 验证口径

启动脚本、压测和精度工具在插件仓库外。短测使用原生 `vllm bench serve`：random 输入 8192、固定输出 1024、range 0、temperature 0、ignore_eos、seed 42；C1/2/4/8/16/32/64 每档请求数等于并发数。核对每条完整输出和全部请求成功，同时检查 VMFault、服务健康及抢占。当前 C128 按用户要求暂缓。

精度使用同一组固定 10 题 HumanEval smoke；失败结果必须保留，不能以单并发通过掩盖批量失败。单请求短测不能证明稳定性，持续 BS1 另跑三轮、每轮 10 条请求。

`1000 / mean TPOT(ms)` 是此处单独列示的纯 Decode TPS；原生 `Output token throughput` 包含 Prefill、排队和排空，作为另一项指标保留。具体请求的 Decode 速度按 `(输出 token 数 - 1) / (请求延迟 - TTFT)` 计算。
