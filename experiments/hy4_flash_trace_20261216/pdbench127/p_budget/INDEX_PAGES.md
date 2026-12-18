# HY4-Flash P16 · 合并 DeepGEMM 的前缀打分

只对 p4drmap 增加打分页表处理，另存为 p4jmap。保持 16 卡 W4A8、PCP16/EP16、MegaMoE 四波、分桶离线映射、40960 token 预算、单步位置复用和原始客户请求。默认对照不变。

## 依据与边界

- Core 0.33 的 PCPManager._iter_rank_chunks 给每个 rank 分配前后两个片段，_reorder_segments 按请求和片段起点排序。请求可能只有一个非空片段。
- ef0832f 的 gfx938 FP8 前缀实现虽然要求二维表，但同一次调用只按列查页号。它要求连续的 64 × 132 字节物理页。每页的 8192 字节键和 256 字节缩放按原始字节复制。
- 新路径先验证所有有效页和行上界。只有相邻片段的共同可见页号逐个完全相等时，才用较长的表为两段打分。每行保留独立上界，跨请求的不同后缀绝不共用同一映射。即便只差一个页号，也保留两次独立调用。
- 同一次打包可以复用与首行连续相同的物理页，首次不一致之后独立复制。每个打包缓存最多 64 MiB。层间只复用页号、重映射和区间。新层重新读取自己的 KV，新前向重新生成计划。首层需要一次设备到主机的校验，若页表对象改变则重新检查。重用依赖同一前向内元数据不被原地改写。
- 通用控制为 p4dmap。比较 p4drmap 与 p4jmap 才能隔离合并与打包的合计影响。两者都启用单步复用。AITER 与两组 DeepGEMM 的速度差需另测。

## 离线重放

在 pdbench127 目录运行。VARIANTS 指向已通过 INDEX_STEP.md 核验的目录，PLUGIN 为实验 worktree 根目录，CORE 是保存的 0.33 PCP 源文件，WHEEL 是 ef0832 wheel。

```bash
set -eo pipefail
python3 -B p_budget/index_pages_variant.py "$VARIANTS" "$PLUGIN" | diff - p_budget/index_pages_pins.json
python3 -B -m unittest test_idx_variant
python3 -B p_budget/test_index_pages.py
python3 -B p_budget/index_pages_replay.py "$VARIANTS" "$CORE" "$WHEEL" > pages_replay.jsonl
python3 -B p_budget/check_pages_offline.py "$VARIANTS" > pages_harness.jsonl
```

重放基于真实 Core 切分逻辑、实际试验代码及 wheel 中的 Python 接口，使用合成页表、CPU 参考算术和缩小的页间距。16 卡布局同时覆盖共享及完全独立的请求页表。正式数据的物理页分配和实际每请求切分无法从旧 trace 唯一还原。下面列出合成场景下每卡每层的打分调用数，128 MiB logits 上限不变。

| 客户桶 | 代表性调度 token | 分开打分 | 合并打分 | 单层打包次数 |
|---|---|---:|---:|---:|
| 256K | 4744 | 2 | 1 | 2 → 1 |
| 256K | 4736 × 5 | 10 | 5 | 10 → 1 |
| 1M | 17776 | 4 | 3 | 2 → 1 |
| 1M | 17776、17776、5408 | 10 | 7 | 6 → 1 |

独立的 check_pages_offline.py 只验证完整尺寸下的页标记、掩码和测试分支。没有执行设备内核。调用数或打包量的减少都不能直接换算为吞吐收益。

## 127 获得时段后

先按 DG_MQA.md 验证 p4dmap。更新控制目录时须同时放置 mqa_module.py。p4jmap 与 p4drmap 逐桶从各自的源码目录加载，同一个随机输入、相同 2015232 字节跨页步长。每组 3 次预热，7 轮轮换计时。单次计时分别记录首层重建和同表复用场景。对全部行严格比较 Top511，失败保留差异，不放松门槛。

```bash
N=/model_copy/chenhw5_hy4_night_20261216
LEAF=adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/indexpool_deepgemm.py
BUCKET=256k
python3 -Bu p_budget/check_dg_mqa.py "$N/variants/p4jmap_${BUCKET}_ef0832/$LEAF" \
  --paired-control "$N/variants/p4drmap_${BUCKET}_ef0832/$LEAF" --device 0 --repeat 7 \
  > "paired_${BUCKET}.jsonl" 2> "paired_${BUCKET}.log"
```

微测通过后，主机端每次只起一个实例，分别跑 p4drmap 和 p4jmap。检查 16 个 PID 的合并日志和实际 FP8 内核，核对有效步内 98 次 AllGather、2 次 AllToAll。独立预热和 profile 不能混入 pdbench 正式测量。比较相同并发的两轮 TTFT、RPS、单卡输入和未命中 TPM、C9、抢占、APC 和精度。

```bash
python3 -B run_candidate.py p4jmap 256k
python3 -Bu run_candidate.py p4jmap 256k --start
```
