# HY4.1-Flash D buckets on node127

Runtime uses DP8+EP8, DFly5, `HIP_GRAPH_ACCUMULATE_DISPATCH=0`.

## Validated buckets

- 6.67 ms bucket: `active=2`, C16, `HCU_HY4_FLASH_LL_GEMM_HINT=32`. Two formal rounds average about 6.536 ms and 2082 output tok/s. PC hit is about 99.91%, draft acceptance about 69.15%.
- 10 ms bucket: `active=8`, C37, `HCU_HY4_FLASH_LL_GEMM_HINT=32`. Two formal rounds average about 9.321 ms and 3310 output tok/s.

The conversion used for the customer single-card TPM percentage is `output_tok_s * 60 / 8`. C18 is above the 6.67 ms limit. C38 with hint32 is above 10 ms. C38 with hint16 is valid but lower throughput than C37.

## Rejected single-variable tests

- `activation_workers=32`: about 6.619 ms, slower than the 64-worker baseline.
- `GEMM_HINT=64`: 6.712 ms, rejected.
- `GEMM_HINT=32`: small stable improvement at C16, retained.

## Trace hotspots

The complete rank0 trace aggregates roughly 3.79 s in W4A8 DeepGEMM decode, 2.39 s in sparse FlashMLA H32/H64, 606 ms in DP metadata RCCL, 593 ms in RMSNorm, 508 ms in indexer+attention, and 337 ms in DtoD copies. `hipEventSynchronize` is an aggregate profiler event and must not be removed without identifying the producer dependency.

## 2027-01-03 DeepGEMM decode grid follow-up

Using the node127 DP8+EP8 service, DFly5, active=2, and the same 256K customer client, the existing decode grid 128 was compared with two single-variable alternatives. Each alternative used a complete fill, touch, and C16 formal round with 200 successful requests. `HIP_GRAPH_ACCUMULATE_DISPATCH=0` remained enabled.

| `DG_W4A8_MLS_DECODE_GRID` | mean TPOT | output throughput | result |
| ---: | ---: | ---: | --- |
| 64 | 6.924 ms | 1,985 tok/s | rejected |
| 128 | ~6.54 ms prior baseline | ~2,082 tok/s | retained |
| 256 | 6.900 ms | 1,995 tok/s | rejected |

The alternatives increased TPOT by about 0.36--0.38 ms. The service was restored to grid 128 after the tests. An attempted `DG_HY41_EP8_TAIL=5` startup was rejected by the installed D8 specialization assertion, so the production setting remains tail 8 and no tail result is counted.

## 2027-01-03 combine-cache safety check

`DG_W4A8_MLS_CACHED_COMBINE=1` was tested at service startup. The installed D8 path's real-checkpoint parity gate failed before serving requests (`real checkpoint MegaMoE versus DeepEP error exceeds the numerical gate`), so no performance number was recorded. The option was removed and the service was restored to the default uncached combine path. This candidate is rejected for the current build.

## 2027-01-03 hardware queue count 3

A paired C16 replay tested `GPU_MAX_HW_QUEUES=3` against the production value 4. Both 200-request rounds completed successfully with the same PC hit and draft acceptance checks.

| queue count | round 1 mean TPOT | round 2 mean TPOT | average output |
| ---: | ---: | ---: | ---: |
| 3 | 6.552 ms | 6.580 ms | 2,075 tok/s |

This did not improve over the established grid-128/queue-4 baseline and was reverted to queue 4.

## 2027-01-03 DFly paired RMSNorm ablation

The existing `dfly_rms_pair` kernel was enabled only for a controlled node127 test via
`HCU_HY4_FLASH_DFLY_PAIR_NORM=1`. It replaces the two DFly correction RMSNorm calls
and the following concatenation for the guarded BF16 shape. Two complete C16 runs
completed successfully with the same 200-request protocol:

| round | mean TPOT | output throughput |
|---|---:|---:|
| 1 | 6.604 ms | 2,076 tok/s |
| 2 | 6.627 ms | 2,072 tok/s |

The mean is about 6.615 ms and 2,074 tok/s. The retained baseline is about 6.536 ms
and 2,082 tok/s, so paired RMSNorm is slower by about 0.079 ms and was disabled.
The service was restored to the prior production configuration after the test.
