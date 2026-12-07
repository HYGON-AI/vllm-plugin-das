# 2026-12-07 BS1 解码热点与 launch 预算复核

测量条件：8192 输入、1024 输出、BS1、原生 learned MTP2、私有 INT8 prefix131072、QSA combo。正式40请求253.751366826 token/s、TPOT3.940865472ms，排除prefill与首SSE chunk。以下是另外采集的 profiler 结果，不能直接替代正式时延或预测TPS。

两份恢复配置trace均为24 steps、72次图重放、23040个kernel，即960 kernels/step、3 graphs/step。按GPU kernel区间求并集，profile窗口空闲比例分别2.74069%、2.73427%；仅凭区间不能把所有空闲归因于CPU。消除这些间隙不足以支撑吞吐翻倍。

| 算子 | 调用/step | profile累计µs/step | kernel时间占比 |
|---|---:|---:|---:|
| joint_gate_ordered | 41 | 1131.732 | 11.41% |
| _qsa_sparse_paged_gqa_splitk_kernel | 12 | 742.528 | 7.49% |
| joint_down_ordered | 41 | 690.646 | 6.96% |
| native GEMM MT16x16x128（GDN/QSA输出链） | 41 | 672.245 | 6.78% |
| hc_down_mfma | 82 | 622.991 | 6.28% |
| qkv_conv | 30 | 566.930 | 5.72% |
| hc_up_mix_tiled | 84 | 558.369 | 5.63% |
| _gdn_mtp_update_kernel | 30 | 467.836 | 4.72% |
| _hc_combine_norm_kernel | 83 | 446.783 | 4.50% |
| hc_down_finish | 82 | 442.264 | 4.46% |
| screen | 1 | 286.372 | 2.89% |
| packed_dense | 3 | 280.497 | 2.83% |
| finish_router | 41 | 254.239 | 2.56% |
| router_project_quant | 41 | 231.199 | 2.33% |
| moe_pair_silu_quant | 42 | 225.645 | 2.27% |
| moe_sum_shared | 41 | 219.612 | 2.21% |
| score_headpack | 11 | 181.129 | 1.83% |
| qkv_int8_splitk | 11 | 175.069 | 1.76% |
| _gdn_mtp_gated_rmsnorm_kernel | 30 | 160.783 | 1.62% |
| quant_ba | 30 | 160.683 | 1.62% |

Native GEMM相邻序列包含 GDN update→gated RMSNorm→GEMM→HC，以及 QSA attention→merge_gate→GEMM→HC。不能仅因为调用多就删除这些必要投影。

当前正在独立冷启动验证INT8筛选后的私有MTP BF16局部重算。它每个head额外约8.46µs，不是组件加速；只在原生greedy草稿且关闭adaptive verification时准入，未知/概率采样owner保留原prefix。其余非最大候选logits为-inf，不能声称与完整BF16分布等价。目标BF16头保持独立，没有周期/合成草稿。

优先级仍看完整链和实测TPS：MoE gate/down、QSA、HC投影/归一化链需组合下降。已关闭的MMAC、expert复用、分组/缓存/tile、共享专家拆分与重叠、MoE→HC融合、QSA union机制不在无新机制时重扫。选择性GDN checkpoint只有约39µs/30层的合成组件估算收益，包含复杂状态生命周期成本后可能消失，继续低优先级保留。

文件 restored-launch-budget.json 包含全部前40项、来源路径和计算口径。vLLM仓库不修改，无commit/push。
