# Qwen4 QSA decode batching

`VLLM_HCU_QSA_DECODE_UNCHUNK=normal` lets the existing FlashAttention reader
consume one batch instead of 40-row slices. Set the variable before worker
startup and recapture graphs when changing it. The default is off.
`VLLM_HCU_USE_CUSTOM_OPS=0`, an explicit `VLLM_HCU_QSA_ATTN_CHUNK_ROWS` or
a custom G8 reader takes precedence.

This is for pure TP1 four-row decode with 41–128 rows, BF16 queries with
16 heads of dimension 256, E5M2 pages of 2144 tokens, two KV heads and
2051 logical slots. Both QSA cache builders must agree on decode. Unknown
phase, prompt tails, mixed batches and Stable Prefix retain original
slicing. The ordinary reader may change BF16 rounding with batch size.
The kernel's split and wave selection remains under FlashAttention control.

Run the QSA routing and graph admission tests in
`tests/vllm033/test_qwen4_qsa_decode_unchunk.py` and
`tests/vllm033/test_qwen4_graph_dispatch.py`.
