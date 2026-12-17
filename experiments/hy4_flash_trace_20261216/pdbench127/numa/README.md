# HY4-Flash 超节点单测参考包核对

核对对象为《HY4_超节点_P与D独立测试_优化参考.md》及其附带的 gfx938_prefill.patch、indexpool_x8.patch。参考包 SHA256 为 `d1c1c1d41cd770c54a6746d6adcc4d15a3c7be00d06b95b584431c949f56af80`。核对时使用 127 的实际启动记录、attn_f610f2e2 插件、W4A8 权重配置和原始客户单端结果。两个补丁均未直接应用。

## 哪些工作值得优先做

| 优先级 | 候选 | 证据与验证方式 |
| --- | --- | --- |
| 高 | 256K 的图覆盖与 CPU 亲和性 | 先独立验证分段图，另跑只改变主线程 CPU 亲和性的 N1。按同一并发比较输入与未命中 TPM、TTFT、两轮离散程度、跨卡提交时差。 |
| 高 | 1M 的 MQA 与临时工作区 | 独立 trace 中每卡每批 MQA 约 191 ms。现有候选 pcompactencode 保留在线分词，检查 16 个 worker 的实际命中。临时压紧 MQA 页不改变长期 KV 页布局。 |
| 中 | 只改长输入 DSA，保留 SWA 和写入 | 参考包在 TP4 144G 上测得预填充从 17.47 s 降到 14.63 s。同样关闭 HiSparse。该时延来自 65536 输入、512 输出、并发 8 的混合测试，不能算作超节点收益。 |
| 中 | 复用物理上相同的历史页 | 当前插件 hy4_static 通过 hy4_prefill_workspace 和 hy4_indexer_workspace 引入去重。Flash 用自己的 FlashSparseImpl 与 FlashCompressedIndexer。已有 mls 目录的单卡原型含页验证与建表，四个共享样本的耗时降幅为 12.65% 至 16.28%，回退样本增加 1.30% 至 2.14%。与文档的同请求双片段复用要区分。 |
| 后续 | D 端调度、主机与 EP 等待 | 需固定活跃批量再对比，先解决客户端自检、草稿和同步等待。参考包 96G 同卡对照中，8 路共同解码时延从 30.15 变到 31.83 ms。整批输出吞吐变高不能证明单 D 更快。 |

## 直接套用的限制

- NMZ 的 gfx938_prefill.patch 要求 TP4、PCP1、Q 头数 8 或 16、最多 303104 行工作区等。当前 TP1、PCP16、H32，P 使用 MegaMoE，D 使用 DP16。Flash 现有 BF16 实验开关也会改变滑窗，不能复现仅 DSA 的改变。适配时要保留真实步幅，核对混合批调度元数据、padding 行和 sink，单独核对数值。
- indexpool_x8.patch 要求原 TP4 专用打包布局、12 层索引及关闭前缀缓存。客户两桶都需要前缀缓存。当前 hisparse_config_compat.py 还有 PCP、DP 限制，不能仅删断言。两个 P 桶现有在线分词实验均无抢占。现阶段优先看计算、提交及按请求复用。
- hy4_ht_int8.py 的路径要求 DeepEP HT、隐藏维度 6144、每个 token 选 8 个专家。当前 Flash 为 3072、512 个路由专家中选 16 个。P 的实测主核是 MegaMoE。离线 EPLB 仍应独立校准。
- 两个桶都按客户 pdbench 分别启动单 P、单 D，P 的正式请求输出 1 个 token，保留原始工具的 8-token 探针。P 的 speculative_config 为 None。只有 D 使用 DFly5 模拟 70%。

## NUMA 证据

127 的 sysfs 显示两个 NUMA 域，各有 8 张 1d94:6430 设备，本地 CPU 集合分别为 0–119、240–359 和 120–239、360–479。没有假设 HIP 序号或 DRM 编号等于 rank。每个旧服务的 16 个 worker 主线程均允许 480 个逻辑 CPU，均出现过跨域变化。按相邻主线程采样的最后运行 CPU 判定，统计覆盖启动后客户计分程序的整个运行窗口，含预热及 D 的填充等步骤。只反映可见变化，不能推出迁移代价或远端访存比例。

| 已结束实验 | 主线程采样总数 | 跨域变化 |
| --- | ---: | ---: |
| segment_pencode_256k | 28000 | 225 |
| segment_pencode_1m | 61120 | 262 |
| base256k 单 D | 272384 | 3189 |
| base1m 单 D | 346448 | 908 |

目录下的四份 JSON 保存按 rank 汇总的统计。各次运行时长不同，不能直接比较次数。

## N1 试验与回退

只保留为候选，尚未测得吞吐收益。容器内 vLLM 的 numa_utils.py 在 worker 启动参数中附加 membind。为了分开评估，N1 在本次服务自己的模型构造入口调用 sched_setaffinity(0, …)，只改变当前主线程的 CPU 集合。后续新线程可能继承，已创建的其他线程保持原样。不调用内存绑定，不改主机全局策略，不操作其他进程。首次访问分配仍可能间接受影响。

1. 在实验目录运行 `python3 -B -m unittest numa.check check_pause`。prepare.py 从原控制组目录生成隔离变体，只新增 p_local.py 并修改副本的 vl_model.py。保持原服务和客户工具不变。
2. `run_candidate.py pn1encode 256k` 对照 pencode。若采用加宽图，使用 pn1wideencode 对照 pwideencode。未加 --start 时只校验配置。不能把图与绑核同时改动后算作绑核收益。
3. 只在目标 worker 中读取当前 HIP 设备的 PCI 地址。用该设备的 sysfs NUMA 域、本地 CPU、容器允许 CPU 的交集设置。控制器在测前验证 16 个唯一的 rank、设备和 PCI 地址，每域 8 个。测后核对采样。不能验证时不采用该组结果。
4. 回退时退出该次服务并使用原控制组入口，无需还原机器的系统设置。
