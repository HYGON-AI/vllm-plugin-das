# BF16 register split and MoE to HC statistics, 2026-12-07 09:22:46

Goal500 remains active and unmet. Retained process measurement: 257.249903314 pure decode token/s, TPOT 3.887270654 ms,40 actual BS1 requests,8192 input/1024 output. Prefill and first SSE chunk excluded, slow requests retained. Current configuration smoke10/10; no fresh full164 and no historical full score transferred. Health200. No serving restart or implementation hook from this phase.

## Direct BF16 register split

Native checkpoint NK operands, four-block register prefetch, original128K accumulation association, split4 output/split16 HCdown. Twelve integer-input raw MMAC oracle cases passed. Output plus following native HC combine/norm passed48 original .003 NRMSE boundary cases. This tolerance was unchanged and does not mean bitexact output. Across41 rotated actual output banks and12 alternating rounds, complete output+following HCnorm cost 16.013971674 -> 41.239974945 us, wins0/12. Close this output profile.

HCdown strict bitexact qualification failed in the11th HC case, layer14 mlp HC,scale1. Full down maxabs0.000244140625,mixed0.00390625,injection exact. No HC timing performed. Close this profile too. Whole job has59 stage cases plus12 raw MMAC groups.

Original controller/probe status remains failed because final metrics auditing used a function-shadowed variable. Numeric/timing work had already completed. Separate CPU-only post-execution recovery validated before/after/current success counters, preserved original failure/source/binary/timings, and corrected only canonical probe variable naming. Recovery did not run GPU tests or convert the original status to success. Native compiler warning and original tested binary/build hashes are preserved, no silent rebuild.

Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/bf16-register-split-085910; recovery /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/bf16-register-split-085910/post-audit-recovery.

## MoE terminal sum and HC tile statistics

The producer computes exact sequential8-route MoEsum, BF16 sum cut, shared add BF16 cut,4stream combined residual and512element tile square sums. The consumer loads four statistics per row/stream, normalizes128column BF16 tiles and uses native HCdown MMAC/split16 finish and unchanged up/mix. It materializes all6 original stage outputs for qualification. This removes a launch but moves normalization work into the down CTAs.

Original and reduction-axis variants both stopped after30 boundary cases: next-layer9 checkpoint perstream weights from MoE layer8,contiguous,scale100. MoEblock/combined residual/injection were exact, one normalized BF16 value differed by0.00390625. No timing or serving integration for either failing variant. Failed input fixture saved by the axis run.

Diagnostic reconstructed the failed fixture using the native two-axis normalization layout: all512element tile statistics were exact, full reconstructed normalization was bitexact. The four-statistic reduction differed: saved CPU FP32 arithmetic matched all12 native row/stream totals with left-to-right ((s0+s1)+s2)+s3, whereas the consumer tree matched (s0+s2)+(s1+s3). Tested FMA on/off and explicit FMA choices did not repair that reduction mismatch. This is a fixed-fixture arithmetic diagnosis, not a general claim about Triton reduction semantics or GPU speed.

The ordered retry first failed compilation because the introduced statistic pointer variable reused a later normalized activation variable name; original failure/source preserved at /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-ordered-091851. Fixed variant explicitly loads four FP32 statistics and folds left-to-right. Full qualification passed360 cases, all6 stage outputs bitexact:144 synthetic boundary cases,192 real saved M3 input positions across6 actual full-MoE weight banks,24 zero/tiny/padding cases. Synthetic residual/injection and next-layer checkpoint HC weights are explicit offline fixtures; layer39 wraps to0 only for this test, not a production owner proof.

Producer37VGPR/0spills/1024B LDS,consumer54VGPR/0spills/8192B LDS. Complete MoE->HCdown/finish/up timing covers all allocations and launches,6 actual full weight banks,12 alternating pairs. Baseline 78.776535061 -> candidate 88.527073463 us, wins0/12, 12.377% slower. Close this statistics-to-normalized-down design; no owner, serving restart, extra HumanEval or model TPS gain claimed. Fewer launches and zero spills did not establish faster complete execution.

Evidence: original /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-090733; axis /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-axis-091219; diagnostic /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-diagnostic-091501; final /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-stats-ordered-fix-092016.

## Read-only clocks

Failed unsupported CLI attempts retained in gpu0-clock-readonly-090038; corrected idle query in gpu0-clock-readonly-090219. hy-smi reports manual,sclk1350MHz at level8,max1350,mclk875,fclk1300,soc1200MHz,power limit800W,idle package154W,edge27/junction32/memory37C. Current reasonIDLE,historyPPT15/thermal0. These idle samples cannot establish under-load throttling or usable1600MHz (supported list has an unnumbered marker but no selected1600level). No clocks,power limits or other system settings modified. No useful compute utilization inferred from CU activity.

Only plugin implementation changed,branch dev/qwen4-35ba3b-bs1-tpot,no commit/push. vLLM diff SHA256 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. HIP_GRAPH_ACCUMULATE_DISPATCH=0,native learned MTP2,shared-expert multistream off,no periodic/synthetic speculation. Tests ran sequentially with no formal serving requests and success counters unchanged. Existing retained trace remains the latest formal process trace; this phase produced isolated qualification and timing artifacts only.
