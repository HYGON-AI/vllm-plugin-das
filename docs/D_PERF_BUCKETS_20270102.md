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
