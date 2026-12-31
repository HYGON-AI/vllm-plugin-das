# HY4.1-Flash ep8d149 migration gaps

This is a read-only audit of the isolated migration. It does not modify the
production tree.

## Adapter differences

The isolated adapter has 443 Python files and Xu's ep8d149 source has 445.
Two files are absent from the isolated tree:

- `models/hy_v4_flash/add108.py`
- `models/hy_v4_flash/mqa132.py`

Xu's latest `compressed_indexer.py` adds an M48 branch for `tokens == 48` and
`width16 in (32768, 98304)`, calling `mqa132.execute`. The corresponding MQA
kernel is required. Xu's latest `core_moe.py` adds the `HY41_ADD108=1` fused
sum/RMS path. The isolated tree already has D135/D136/D139 extensions in
`corr109.py`, `hy41_heads.py`, `masked58.py`, and `qkv103.py`. Those changes
should be retained while manually adding the two missing upstream features.

## External runtime assets used by Xu's adapter

The source has the following hard-coded paths. They must be mounted in the
container or changed to an explicit experiment root.

```
/workspace/d102/dg102/            # DeepGEMM/D102 implementation and .so
/workspace/d106/kernel106.so
/workspace/d132/kernel132.so
/workspace/d80/roc.so
/workspace/mqa18/index16.so
/workspace/mqa19/index19.so
```

The source assets are under
`/model_copy/xuwq/hy4.1-flash-int4/persistent/S7/xuwq_hy41_s7_decode_1230/`.
An archive containing those six directories is available at
`/home/chenhw5/hy41_d8_required_libs.tar.gz`.

`mqa132.py` imports `/workspace/d132/kernel132.so` and only activates for 48
rows. Copying the Python file without the binary will fail when the graph
captures that shape.

## D76 warning

The Xu `ep8d149` HY4.1 reference does not require `D76_LM_HEAD`. A D76
fingerprint failure is therefore evidence that an old HY4 D76 overlay was
mixed into the HY4.1 startup. Run the clean Xu reference first. If D76 is
added later, generate its table and libraries in the current 127 container,
because the fingerprint includes the GPU model and `/opt/dtk` libraries.

There is a precompiled BW1301 candidate bundle at
`/home/chenhw5/d76_bw1301_lm76_bundle.tar.gz`, but it is from an older HY4
experiment and must pass per-rank `D76_READY ... FP32_BITS_OK` before being
used for any performance comparison.
