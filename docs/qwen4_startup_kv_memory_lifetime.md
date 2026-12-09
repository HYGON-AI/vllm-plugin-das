# Qwen4 startup KV memory lifetime

The QSA live diagnostic must not own the tensors passed to
`qsa_select_paged_tokens`. During CUDA/HIP graph memory profiling, those inputs
include views into a temporary unified KV allocation. Keeping even one view
alive retains the entire backing allocation after vLLM tears down the profiling
cache.

The ordinary non-KV memory profile runs before that allocation exists. Graph
memory profiling measures the capture increment after allocating the temporary
KV. Both estimates therefore assume the temporary KV is released before the
real cache is allocated. A diagnostic strong reference violates that assumption
and can cause an OOM despite the reported available KV budget.

`low_latency_qsa_headpack_native._live` stores weak references for tensor
arguments. `validate_live()` resolves them only for the explicit idle-worker
audit and drops expired entries, reporting their count in `expired_profiles`.
It never substitutes old inputs or cached outputs into inference. The scoring,
top-k, graph replay, and cache-budget calculations are unchanged.
Restart workers after updating the plugin; replacing the source file does not
change references already held by a running Python process.

When checking this failure, record allocated and driver-free memory before
temporary KV initialization, after graph capture teardown, and before real KV
allocation. Use the backing storage size and references to identify retention;
the small size of an individual tensor view does not describe how much memory
it keeps alive. The allocator's reserved-but-unused memory alone cannot explain
a live tensor allocation, and `empty_cache()` cannot free one.

On 2026-12-09, a capacity simulation on nmz30 GPU2 kept 96 GiB available
and used an 86.4 GiB service budget. Both versions measured the same
1.546875 GiB graph capture increment. After profiling teardown, the original
plugin retained a 9,300,279,296-byte temporary KV storage; allocated memory
was 46.40612 GiB and driver-free memory was 42.56641 GiB. With weak diagnostic
references, allocated memory returned to 37.74392 GiB and driver-free memory
to 51.23438 GiB. This isolates the temporary KV lifetime from the budget
calculation. Capacity simulation does not replace validation on a physical
96 GiB device.
