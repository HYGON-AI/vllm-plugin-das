# HY4-Flash 单 P 的 DeepGEMM IndexPool 试验

本轮只切换稀疏索引打分算子，保持 W4A8 权重、fp8_ds_mla 缓存、PCP16/EP16、40960 调度预算、原有分桶路由表和 MegaMoE 四波配置。256K 对照 p4map，1M 对照 p4cmap，后者保留长输入分块写入。新候选统一叫 p4dmap。默认关闭 HY4_P_DG_MQA。显式启用 prefix 时配置不匹配会拒绝运行。FULL 图和捕获阶段保留原实现。

## 版本和接口

127 容器 chenhw5_hy4_flash_d_20261213 使用 DTK 26.10、PyTorch 2.13.0、CPython 3.12、HIP 7.2.26365，设备为 gfx938。本轮固定 DeepGEMM 2.1.0+dtk2610.torch2130.2612161609.gef0832。源码依据为 deepgemm-das 的 ef0832f。

- deepgemm/paged_mqa_logits.py 的 SHA256 为 95819df7ded0585f8fd3bb309ade0ee3c5a35b3354dd60418cd76e0fcced9115。
- csrc/arch/wrapper/paged_mqa_logits_dispatch.cu 定义了 metadata 和打分接口，FP8 使用 next_n=1，传入 (q, None)。索引器保留 16 个头和原来的缩放顺序。
- csrc/arch/gfx938/paged_mqa_logits/paged_mqa_logits_prefill_fp8_impl.hpp 的前缀路径按一张页表读一个请求段。逐段取有效物理页，保留页内 8192 字节键值和 256 字节缩放。跨请求共享前缀会重复打包。每层一次主机同步，显式统计页打包、分段发射和 Top511 的开销。
- 仅上界以内的 logits 有定义。输出交回原选择器和组展开逻辑。非法页、乱序和非法 owner 在调用内核前报错。
- 上机前必须确认原有临时分支和容器保持一致。禁止以导出符号存在或 CPU 测试通过推断加速。

## 在 pdbench127 目录离线构建

在原有已校验的 variants 目录旁生成两个新目录。保留原目录不动。VARIANTS 指向绝对路径，PLUGIN 指向本 Git 仓库根目录。

```bash
python3 -B -m unittest test_idx_variant
python3 -B p_budget/test_dg_mqa.py
for bucket in 256k 1m; do
  python3 -B p_budget/dg_mqa_variant.py "$VARIANTS" "$bucket" "$PLUGIN" | diff - "p_budget/dg_mqa_${bucket}.sha256" || exit 1
done
```

另外运行 `python3 -B p_budget/dg_mqa_replay.py "$VARIANTS" "$WHEEL"`，其中 WHEEL 是原始 ef0832 wheel 的完整路径。回放提取两个实际候选的 Python 前向打分段、FP8 量化、Top511 和索引展开逻辑，通过 wheel 的原始 Python 封装调用 CPU 替身。覆盖多段、乱序物理页、共享前缀、部分尾部、无效行、FULL 和 PIECEWISE、捕获及非 PCP。检查 16 头路径与 32 头补零路径的输出，无法验证实际设备上的 FP8 指令、舍入、驱动和耗时。

候选目录使用 ef0832_v2 后缀。独立 PID 日志与按 rank 检查内核的 trace 分开保存，避免依赖插件的 info_once 日志过滤设置。

## 节点可用后验证

先把两棵新目录原样放入原共享挂载目录的 variants 下。启动器在 127 专用工作区运行，沿用已有的控制脚本、部署锁、节点预约和停止检查。客户 kit 与请求体保持原样。先在空闲容器内跑精度和速度对比。新算子和 AITER 分别预热三次，按随机次序交替计时，检查完整 Top511、零长度、页界、尾部和污染页表。出现差异保留失败记录，先定位数值原因。

```bash
N=/model_copy/chenhw5_hy4_night_20261216
SOURCE="$N/variants/p_dgmqa_256k_ef0832_v2/adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/indexpool_deepgemm.py"
python3 -Bu p_budget/check_dg_mqa.py "$SOURCE" --device 0 --repeat 7 > dg_micro.jsonl
```

回到 127 主机对应控制目录。先单独预检，再按 256K、1M 顺序各自起服务，单次只运行一个角色。脚本会检查独立预热与正式输出、16 个 worker 的独立 PID、PCP 和 EP 激活记录及单独的诊断 trace。检查预热的编译、缓存和延迟记录后再采信测量结果。出现 AITER 残留或缺失原生 kernel 时排查，不纳入新路径成绩。客户验收另看 kit 的 submission_grade 和精度要求。

```bash
python3 -B run_candidate.py p4dmap 256k
python3 -Bu run_candidate.py p4dmap 256k --start
python3 -B run_candidate.py p4dmap 1m
python3 -Bu run_candidate.py p4dmap 1m --start
```

正式判断对照相同并发下的平均 TTFT、P95、RPS、实测前缀命中、单卡输入与未命中 TPM。预热、服务启动和 profile 独立保存。确认精度和收益前保留两组旧对照。
