# BS1 launch reductions and native MTP index refresh, 2026-12-07 07:30:20

Current retained puredecode 256.374779122TPS / TPOT3.900539684ms, 40real requests. Goal500 reached:False. No periodic/synthetic proposals. Fresh quality is configuration-specific; do not transfer historical full164 scores.

## launch-reduction-combo-serving

Candidate /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-retry-064705/launch-reduction-combo: 257.984127896TPS / TPOT3.876207456ms, 80requests, smoke10.

Retained: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/launch-reduction-combo-retry-064705/launch-reduction-combo. Reason: Cold smoke10, actual path and independent clean80 performance gate passed.

## native-mtp-index-refresh-serving

Candidate /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp-index-refresh-serving-063304/mtp2-fresh-index: 256.915744902TPS / TPOT3.892326647ms, 40requests, smoke10.

Retained: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp-index-refresh-serving-063304/prefix131072-restored. Reason: Recomputing native MTP index at each draft step did not clear0.5pct plus independent-repeat end-to-end gate.

## Separate actual trace audit

| Directory | Workload | kernels/step | graph-external kernels/step | GPU interval idle % | indexer calls/step |
|---|---|---:|---:|---:|---:|
| greedy-rejection-serving-060025/prefix131072-restored | code | 960.0 | 54.0 | 2.790 | 11.0 |
| greedy-rejection-serving-060025/prefix131072-restored | prose | 960.0 | 54.0 | 2.773 | 11.0 |
| launch-reduction-combo-retry-064705/launch-reduction-combo | code | 952.0 | 46.0 | 2.763 | 11.0 |
| launch-reduction-combo-retry-064705/launch-reduction-combo | prose | 952.0 | 46.0 | 2.768 | 11.0 |
| launch-reduction-combo-serving-061530/launch-reduction-combo | code | 952.0 | 46.0 | 2.761 | 11.0 |
| launch-reduction-combo-serving-061530/launch-reduction-combo | prose | 952.0 | 46.0 | 2.768 | 11.0 |
| native-mtp-index-refresh-serving-063304/mtp2-fresh-index | code | 954.0 | 45.0 | 2.700 | 12.0 |
| native-mtp-index-refresh-serving-063304/mtp2-fresh-index | prose | 954.0 | 45.0 | 2.704 | 12.0 |
| native-mtp-index-refresh-serving-063304/prefix131072-restored | code | 952.0 | 46.0 | 2.767 | 11.0 |
| native-mtp-index-refresh-serving-063304/prefix131072-restored | prose | 952.0 | 46.0 | 2.775 | 11.0 |

Profile durations below are not unprofiled timings, and GPU interval idle is not proven CPU attribution.

| Kernel | calls/step | profile us/step | kernel time % |
|---|---:|---:|---:|
| joint_gate_ordered | 41.0 | 1130.212 | 11.507 |
| _qsa_sparse_paged_gqa_splitk_kernel | 12.0 | 722.588 | 7.357 |
| joint_down_ordered | 41.0 | 675.819 | 6.880 |
| Cijk_Alik_Bljk_BBH_MT16x16x128_SE_AMAS3_BW_DTL0_BL1_DRB16_ALT_KME0_DRMT_NMZ0_ETSP_EPS0_FL0_GRVW2_GSU1_ISA938_IU1_KME_GRCMn2_K1_KLA_LDL1_LRVW2_MAC_MMAC_BW1_MMAC_KM0_MMAC_KME1_NBWB1_NLCA1_NLCB1_OLDSR0_PGR2_PLR1_RK1_SU0_SUM0_SUS256_SVW4_TT2_2_TLM0_ULDSWM0_USFGRO0_USSB0_VAW1_VSn1_VW2_WG8_8_1_WGM1 | 41.0 | 666.772 | 6.788 |
| hc_down_mfma | 82.0 | 620.645 | 6.319 |
| qkv_conv | 30.0 | 571.930 | 5.823 |
| hc_up_mix_tiled | 84.0 | 558.429 | 5.685 |
| _gdn_mtp_update_kernel | 30.0 | 461.196 | 4.695 |
| _hc_combine_norm_kernel | 83.0 | 446.210 | 4.543 |
| hc_down_finish | 82.0 | 443.918 | 4.519 |
| screen | 1.0 | 286.772 | 2.920 |
| packed_dense | 3.0 | 280.724 | 2.858 |
| finish_router | 41.0 | 257.499 | 2.622 |
| router_project_quant | 41.0 | 239.039 | 2.434 |
| moe_pair_silu_quant | 42.0 | 226.078 | 2.302 |
| moe_sum_shared | 41.0 | 220.519 | 2.245 |
| score_headpack | 11.0 | 179.616 | 1.829 |
| qkv_int8_splitk | 11.0 | 174.616 | 1.778 |
| quant_ba | 30.0 | 162.077 | 1.650 |
| _gdn_mtp_gated_rmsnorm_kernel | 30.0 | 161.390 | 1.643 |

Full paths, structural audit, experiment decisions and complete top40 per trace: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/native-mtp-index-refresh-serving-063304/launch-reduction-index-final-analysis.json. Only plugin edited; no commit/push. vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.
