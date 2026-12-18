# HY4-Flash P16 单步复用试验

目标是减少同一批数据在 12 个 IndexPool 层之间的重复准备，并验证主机发射能否跟上小批次。保持 16 卡 PCP16/EP16、W4A8、fp8_ds_mla、MegaMoE 四波、分桶离线路由、NUMA、40960 token 预算和客户 pdbench 请求不变。对照和优化分开启动，避免图和缓存相互污染。

## 改动范围

Core 0.33 的 PCPManager.build_attn_metadata 在一个前向中把同一个 PCPTokenMapping 赋给各层。Flash 模型遍历各层时传入同一份位置张量。第一层完整收集三轴位置并按原有映射还原，后续 11 层直接读取。12 组索引键仍分别收集，KV、tail、logits 和 Top511 均独立计算。逐层检查映射、位置视图、流和层顺序。最后一层移除前向上下文里的引用，下次第一层强制重算。发现契约变化时终止试验，避免单个 rank 单独多发通信。FULL 模式及图捕获保留原路径。

按 query_start_loc、seq_lens、实际行数和压缩比复用只读查询元数据。DeepGEMM 组对同一页表视图、owner、upper、页容量和宽度复用已校验的段长度及上界。换表或边界不同会重做检查。前提是这些张量在同一 forward 内不被原地重写。每次仍读取本层实际的缓存页。原始 DeepGEMM 开关及 v2 试验目录保持独立。

## 对照与证据

| 客户桶 | AITER 原组 | AITER 复用 | DeepGEMM 原组 | DeepGEMM 复用 |
|---|---|---|---|---|
| 256K | p4wmap | p4rmap | p4dmap | p4drmap |
| 1M | p4cmap | p4rmap | p4dmap | p4drmap |

256K 的 p4wmap 使用 p4map 同一套服务参数，另做与新组相同的独立预热。已有 p4map 旧成绩缺同样的预热，p4wmap 的 C9 仍失败，只供诊断。1M 四组均使用分块写入。优先验证 p4dmap，再按精度和耗时选择复用组。单独比较 AITER 两组反映位置和查询元数据的合计变化。DeepGEMM 两组还包含分段校验复用，不能据此把总收益归因给任何单项。

在 947a 的 4744 token 步骤，后 11 次位置 AllGather 的设备事件累计时间按卡平均为 6.499 ms，其中约 5.660 ms 在最后一张卡进入对应 HIP 调用之前，可能已包含传输。1M 旧 p4cmap 的这 11 次每步约 0.69 至 0.70 ms。旧 p4map 256K 和 p4cmap 1M 的查询元数据设备时间分别约 67.4 和 63.1 微秒每步。小批次可能受益于减少 CPU 提交。省下的通信等待可能转移到下一次调用，不能把旧事件累计耗时当成可获得的收益。

## 复核和启动

在 pdbench127 目录操作。先按 DG_MQA.md 构建两个原有 v2 目录并保留对应对照。VARIANTS 为原始试验目录的绝对路径，PLUGIN 为仓库根目录，CORE 为留存的 Core033 源文件目录，WHEEL 为 ef0832 包。CPU 回放执行 Core 布局与还原、试验目录中的位置路径和 wheel 的 Python 打分接口。用模拟集体通信和 CPU 参考算术代替设备计算。

```bash
set -o pipefail
python3 -B p_budget/index_step_variant.py "$VARIANTS" "$PLUGIN" | diff - p_budget/index_step_pins.json
python3 -B -m unittest test_idx_variant
python3 -B p_budget/test_index_step.py
python3 -B p_budget/index_step_replay.py "$VARIANTS" "$CORE" "$WHEEL"
```

仅在 127 获得使用时段后部署。先在专用控制目录确认已更新控制脚本、相应 variants、预热输入和路由。按 DG_MQA.md 做硬件 Top511 对照并留存异常。按下列形式每次仅跑一个候选，改 TRIAL 和 BUCKET 选择其他组。预检不带 --start。

```bash
TRIAL=p4drmap
BUCKET=256k
python3 -B run_candidate.py "$TRIAL" "$BUCKET"
python3 -Bu run_candidate.py "$TRIAL" "$BUCKET" --start
```

分离独立预热、正式客户端结果与诊断 trace。检查预热覆盖、编译、Graph、APC、抢占、重复间离散及 kit 自检。未稳定或未通过自检的记录保留用于诊断。新路径要逐 rank 看到正确打分内核，且每步 1 次位置收集、12 次键收集、84 次 MLA KV 收集、1 次隐藏状态收集、2 次 Engram AllToAll。诊断统计另列查询元数据 kernel 次数及 attention 范围内可关联的 DtoH 字节数。复制次数和主机同步次数不必相等。没有对本次新组合做过设备精度或吞吐验证。
