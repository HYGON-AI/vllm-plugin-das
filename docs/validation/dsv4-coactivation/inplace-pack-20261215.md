# DeepEP auto FP8 in-place packing review fix

Review base: 5b12f2083eea51023bc9a5596f95f304cfe713ad (PR 654).

Both native Marlin packers may reorder their input tensors and return views.
Packing masked and contiguous layouts from the same storage therefore corrupts
one or both delegates without changing their storage witnesses. The auto builder
now clones LL weights and channel scales before either packer executes. HT keeps
the original storage and remains the installed layer-parameter owner. Existing
unsupported auto weight-update/offload rejection is unchanged.

CPU regression uses the actual auto builder and ChannelFP8 pack/shape/witness
validation, with mutating, view-returning native-packer doubles. It checks both
pristine inputs, expected byte permutations, distinct HT/LL weight and scale
storage, unchanged scale values and final installed HT witnesses. Both
FULL_AND_PIECEWISE/FULL_DECODE_ONLY and no speculation/5/7 tokens are covered.

2026-12-15 nmz10, no-device container, original paired Adapter source overlay:

- test_deepep_auto.py + test_dsv4_channel_fp8.py: 74 passed.
- In-memory negative control replacing ll_raw cloning with aliasing: all six
  mutating-packer cases fail at the pristine-input assertion (39 deselected).
  No production source was changed for this negative control.
- An initial run with the unrelated C4-only Adapter checkout lacked the
  vllm_all2all API; the passing run uses the model's original paired Adapter.

The tests execute CPU Torch tensors, not native HCU arithmetic. Native packing,
changed-input device Graph replay, full model serving and HumanEval have not
been rerun for this revision; historical model scores do not qualify this fix.
