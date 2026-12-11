# Pure-HIP `gfx936` `v_mmac` Request-Grouped Zero-Contention QSA Selector (`fast_qsa_select`)

Replaces `flash_attn_cuda.qsa_paged_select_tokens` for small decode batches (`num_rows <= 64`, `H=4, D=128, token_topk=2048, compress_ratio=4`) with a 100% CUDA-Graph-safe, tie-immune, exact FP32 top-512 selector:

1. **Request-grouped `v_mmac_f32_16x16x16bf16` scoring**: Groups up to 4 query rows sharing the same `req_id` (e.g., MTP3 `T=4` target tokens × 4 index heads = 16 query rows) into a single `16×16×16` BF16 matrix tile, reading each compressed key from HBM **once per request** instead of 4×.
2. **Zero-contention 3-level radix top-512**: Eliminates the catastrophic 5× tie-bucket atomic contention in vendor `qsa_paged_select_tokens` when many scores tie at `0.0` (e.g. zero/low-entropy KV cache or negative ReLU dot products).

Build: `bash build.sh` → `/root/.local/lib/vllm-hcu/libfast_qsa_select_v1.so`.
Toggle: `VLLM_HCU_FAST_QSA_SELECT=1` (default on).
