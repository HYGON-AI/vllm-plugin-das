# Sparse decode length clamp removal

The 2026-11-28 rank1 trace contains grouped_sparse_native_fp8 MQA followed by launch_clamp_scalar and topKPerRowDecode. Profiling each stage independently identifies the clamp as _decode_row_ends_from_seq_lens inside the top-k helper, not the scorer cleanup flag. The sparse scorer itself emits no aten::clamp.

For next_n=1, scheduler metadata already supplies nonnegative per-row context lengths. Pass those lengths directly to native top-k, including contiguous int32 normalization. This removes a redundant GPU kernel after each sparse scorer. Multi-token next_n>1 keeps its existing row-end construction. No environment switch is needed. The sparse scorer clean_logits=True contract is preserved.

Validation on BW1300_LC:
- Four native top-k layout cases (request, per-row, 2-D, strided/int64) match the legacy selected index sets and a mathematical row-bound reference. Capture/replay and absence of CPU aten::clamp are checked.
- Real FP8 grouped sparse MQA -> native top-k at batch 1/4/16, frozen width 600000, actual context 131072. Graph replay also checks changed context 65536. Selected scores equal the legacy path; tied scores need not choose identical indices.
- GPU trace comparison at batch 4 / context 131072: legacy 4 kernels including one launch_clamp_scalar; fixed 3 kernels with zero launch_clamp_scalar. Both traces must contain the grouped MQA and top-k kernels; an empty collector cannot pass.
- CPU regression confirms next_n=2/8 retains existing bounds handling.

Tests: tests/kernels/test_decode_topk_native_lengths.py and tests/runtime_patch/test_lightop_attention_api.py; existing sparse scorer tests remain unchanged. Kernel-duration sums from the production trace are not predictions of wall-clock savings.

Restart workers and recapture graphs to use the changed helper. No service restart is performed by this patch.
