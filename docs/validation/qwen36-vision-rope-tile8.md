# Exact installed vision rotary kernel with tile8

Base4b186f14 removes the Q/K materialization. This candidate changes one
production file only, ops/vision_strided_rotary.py. The original vLLM, FA,
LightOp and hcu_ops remain installed; there is no native library replacement.

VLLM_HCU_VISION_ROPE_TILE8 defaults to0, retaining tile4. With it enabled,
qualified vision rows>=1024 use BLOCK_M8 and4warps; smaller rows retain tile4.
The same installed rotary_kernel, same output layout and per-element formula
are used. The existing VLLM_HCU_VISION_STRIDED_ROPE gate is still required.

The isolated probe compared5 shapes and8 tile/warp variants. All40 comparisons
pass output bits; the best8192-row variant(m8,w4) passes changed-input Graph.
Large shapes consistently prefer m8,w4; larger tiles are slower despite fewer
CTAs. At262144 rows,8.089407ms falls to6.196211ms (1.3055x). At65536 rows,
2.026444ms falls to1.602965ms (1.2642x). Small1024 rows also improve with
tile8; unmeasured tiny shapes retain tile4. These are GPU Event microbenchmarks.

Actual compiled m8,w4 metadata and assembly report17VGPR,34SGPR,0spills and
zero static shared memory; the hsaco SHA is
a70e066dec7ab8b52faa27693f7127c5d6413a3c64d8c7f0b97f64b00e4fbbc0
for all five shapes. This is static compiler evidence, not hardware counters.

18 CPU contract checks pass. GPU checks were expanded to16 cases covering
both flags, tiny fallback, the1024 threshold,393216 rows, changed-input Graph,
compilation and audit. Those formal GPU checks and model OFF/ON acceptance
remain pending; this candidate is not part of the ongoing550 retry.

The parent copy-removal candidate's first full550 ON was rejected for hidden
SDK retry/token mismatch. Its original-config retry is retained separately.
No new full550 RPS is claimed from this tile experiment.
