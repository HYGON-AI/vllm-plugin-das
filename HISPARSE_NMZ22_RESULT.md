# nmz22 HiSparse 160000+32 result — 2026-11-26

Round 15 on code `d3953ce` returned HTTP 200 with response usage
**160000 prompt tokens + 32 completion tokens**, total 160032, in **714.34 s**.
Both API servers reached READY. The original ordinary-token-ID payload was
unchanged (SHA256 `5b98d6434479450638faa649ea38769608d4927fe681acc4f6b5d304a3ae9799`).

Configuration: DP2/TP4, 12L, DSpark ON (7 draft tokens, original synthetic
acceptance), eager, max model length 200000, GPU KV budget **4294967296
bytes/rank**, host pool 12 GiB/rank, hot buffer 16384, chunk budget 256.
No wheel edits, new branch/worktree, pushes, budget increases or shorter Y.

## Fixes and CPU validation

| Commit | Change |
| --- | --- |
| `d8b7dd7` | Pair packed dense FlashMLA kernel views with writer slot mapping; preserve manager blocks and backing storage. |
| `722c448` | Import kernel and scheduler providers from the HCU plugin in the defining aligned modules, including the prefill adapter. Facade-global patching alone did not redirect inherited methods. |
| `3038742` | Add the plugin metadata's optional `shardq` field; add a fresh-process regression explicitly refusing `vllm._flashmla_C`, checking HCU import/selection, real scheduler construction and FP8/BF16 dispatch. |
| `d3953ce` | Propagate runner `dummy_run` explicitly. Idle DP batches have metadata but no owned resident pages; preserve model/EP execution with native zero-output attention and no HiSparse page access. Real requests retain the NULL-slot guard. |

Latest required CPU regression: `pytest tests/runtime_patch -k 'hisparse or
sp_moe' -q`, devices hidden: **917 passed, 19 skipped, 3757 deselected**, 40.71 s.
Log: `/pod/workspace/kimi31pro/hisparse_handoff/logs/loop_align_r14_cpu.log`.

The HCU provider loads `flash_mla.flash_mla_interface` and its HCU extension;
it does not require the wheel's missing `vllm._flashmla_C`. Import audit:
`hisparse_handoff/logs/round12_flashmla_import_audit.txt`.

## Observed request metrics

One request ran on DP1; four TP workers produced matching DMA/storage counters.
The idle DP0 participated in model/EP execution without HiSparse page access.

| Metric | Observed value |
| --- | ---: |
| gpu_blocks_returned | 156 |
| gpu_blocks_restored | 0 |
| GPU_to_CPU_bytes | 629366400 per active rank |
| CPU_to_GPU_bytes (restore and hot misses) | 0 |
| host_only_pages peak | 0 |
| resident_high_water_blocks | 157 |
| GPU pool high water / capacity | 284 / 1420 blocks |
| GPU KV backing | 4292444160 bytes/rank (active-worker trace) |
| GPU KV budget | 4294967296 bytes/rank |
| Pending transfers / DMA at completion | 0 / 0 |

This proves the specified Y request completes within the fixed KV budget.
Host-only pages, restore and H2D were **not exercised**, so this run does not
prove host-only restore or hot-miss paging under allocator pressure. The known
baseline 125644 is an engine-reported capacity and 119000 is an observed
successful prompt lower bound; the maximum successful baseline X was not
searched. The 12L synthetic DSpark configuration is a capacity debug run.

## Evidence and cleanup

Shared handoff root: `/pod/workspace/kimi31pro/hisparse_handoff`.

- `LOOPDEBUG_STATUS.md`: rounds 01–15, failures and fixes, READY/Y and metrics.
- `logs/loop_align_r15_nmz22.log`: service and HTTP 200.
- `logs/loop_align_r15_y160k.payload.json`: exact request.
- `logs/loop_align_r15_y160k.response.json` and `.summary.json`: response usage.
- `logs/loop_align_r15_nmz22_audit/`: scheduler and worker JSONL traces.
- `logs/loop_align_r15_result.json`: aggregated per-process counters and limits.
- `logs/loop_align_r15_nmz22_cleanup.json` and `.gpu.txt`: no remaining owned
  workers or VLLM processes; eight GPUs returned to **2 MiB/card** at 08:57 UTC.

Pre-existing user changes remain outside these commits.
