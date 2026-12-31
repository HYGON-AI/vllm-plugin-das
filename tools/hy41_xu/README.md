# HY4.1 Xu overlay procedure

1. Run `apply_vendor_hy41.sh dry-run` and review conflicts.
2. Build or mount the required D102/D106/D132/D80/MQA artifacts from the
   manifest. Do not use an old D76 table as a substitute for a current 127
   fingerprint.
3. Build D80 in the exact DTK image with `vendor/hy41_xu/d80/roc_reuse.cpp`.
   The one-handle runtime is required for 96 GiB warmup because the old
   per-shape cache creates repeated rocBLAS handles and status 5.
4. Set `HIP_GRAPH_ACCUMULATE_DISPATCH=0` and detect the actual `roceXX`
   interface. Keep the D80 and DFly optimizations enabled.
5. Validate all eight ranks, bitwise D80 checks, graph capture markers, then
   run the customer client at synthetic acceptance 69.15%.
