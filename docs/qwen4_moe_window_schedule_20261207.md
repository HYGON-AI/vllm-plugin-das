# Small-window MoE memory scheduling diagnostic

Six independent synthetic full weight banks; saved actual M3 route IDs (19 routed experts + one shared). Each configuration has 12 alternating-order graph timing rounds and an all-address integer checksum. Formal serving request counters unchanged. No serving code/config changes or new TPS/quality claim.

| Projection | group32 read us | best grouped us | best duplicate read us | ideal unique read us |
|---|---:|---:|---:|---:|
| gate | 26.455823 | 26.455823 | 25.101657 | 23.183328 |
| down | 15.936656 | 14.699157 | 14.484995 | 13.296662 |

Grouped variants retain the same 25 groups and row checksum mapping; only CTA order changes. Flat variants retain duplicate expert accesses but change reduction granularity. Ideal unique variants precompute the unique-expert list, omit metadata/scatter costs and remove repeated reads. None is a projection kernel. Registers, timing samples and logical/unique payload bytes are preserved separately. Logical payload GB/s is not hardware HBM transaction bandwidth.

The 20/40 MiB unique-window result is below the 2 GiB streaming reference even without arithmetic. This prevents attributing the entire original gap to dot4 arithmetic or assuming the large-stream rate directly applies to each projection. Deployment requires a new mechanism with complete-chain economics; do not simply repeat previously closed group/tile/cache sweeps.

Raw directory: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-window-schedule-051725
vLLM diff SHA256: 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b
