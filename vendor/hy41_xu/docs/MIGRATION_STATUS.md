# HY4.1 migration status

Generated: 2026-12-31T11:29:20+08:00

## Imported components

adapter_extension
adapter_extension/src
experiments
experiments/hy41_flash_ep8
kernel-src
kernel-src/aiter-das
kernel-src/dg_split64
meta
reference_d145
reference_d145/compat
reference_d145/flash
reference_d145/synced
reference_ep8d149
reference_ep8d149/adapter_extension
reference_ep8d149/experiments

## Source references
/home/xuwq/hy4.1-flash-int4/persistent/S7/.../ep8d149 -> reference_ep8d149
/home/xuwq/hy4.1-flash-int4/persistent/S7/.../d145 -> reference_d145
/home/xuwq/hy4.1-flash-int4/kernel-src/hy41-dp8-1230 -> kernel-src/hy41-dp8-1230
/home/xuwq/hy4.1-flash-int4/Hy4.1-flash-INT4-PerChannel -> external model path, not copied

## Current validation
- model index and 132 shards: checked by pod2c1.py s7-v149
- shell/Python syntax: checked by pod2c1.py and migration snapshot py_compile
- service benchmark: pending until current TP2 service exits
- numerical correctness: pending
- customer 256K acceptance target: synthetic_acceptance_length=4.4575 (~69.15%)
- customer 1M acceptance target: synthetic_acceptance_length=4.042 (~60.84%)
