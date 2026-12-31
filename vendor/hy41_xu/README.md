# Xu HY4.1-Flash migration snapshot

This directory is an exact, model-independent snapshot of Xu Wenqiang's
HY4.1-Flash INT4 adapter and EP8 launch files copied from the 127 workspace on
2026-12-31. It is kept under `vendor/` so the existing HY4-Flash code path is
not silently overwritten. Use `tools/hy41_xu/apply_vendor_hy41.sh` to stage it
into a runtime overlay, and validate before switching production.

The source includes D8/D109/D111/D113/D128/D149, DFly5, DeepEP/DeepGEMM,
FLASHMLA_SPARSE, IndexPool, static EPLB, Graph capture and HY4.1's private FP8
DFly head. It also contains the 16-card supernode path. The 16-card path is a
separate configuration with EP16/DP16 and must not be mixed with EP8/D8
settings.

Generated binaries and model shards are intentionally excluded. Required
external artifacts are listed in `docs/MIGRATION_STATUS.md` and the root
`HY41_MIGRATION_MANIFEST.json`.
