# D80 one-handle migration for 96 GiB gfx938

The original Xu D80 runtime cached a separate rocBLAS handle and 64 MiB
workspace for every `(device, stream, m, layout, n, k, dtype)`. During HY4.1
warmup on 96 GiB cards, `rocblas_create_handle` eventually returned status 5
(`rocblas_status_memory_error`) at `m=6, N=1536, K=3072`. This happened before
any GEMM launch.

`roc_reuse.cpp` adds `d74_reconfigure`. `roc80_one_handle.py` keeps one handle
and one workspace per `(device, stream, dtype)` and updates only GEMM metadata
before each call. This retains the D80 solution indices and numerical path,
while removing repeated rocBLAS allocations. The replacement must be built in
the target DTK container and checked with the full 41-layer bitwise warmup.

Build in the exact runtime image:

```bash
hipcc --offload-arch=gfx938 -std=c++17 -fPIC -shared roc_reuse.cpp \
  -I/opt/dtk/include -L/opt/dtk/lib -lrocblas \
  -Wl,-rpath,/opt/dtk/hip/lib:/opt/dtk/lib -o roc.so
```

Do not edit `checks80.jsonl` or reuse a plan table from another device. The
D80 solution indices remain the Xu table, but the current DTK/gfx938 binary
must pass the existing exact-output checks before using it for performance.
