# BGE reranker encoder output validation

On nmz30, image vllm:0.28.1-ubuntu22.04-dtk2610-py3.12-20261127-2113,
run BAAI/bge-reranker-v2-m3 with pooling, BF16, TP1, FLASH_ATTN,
max-model-len 8192, max-num-batched-tokens 16384, max-num-seqs 64.
Weight SHA256: d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286.

The original encoder branch discarded the returned attention tensor and used
an output buffer that the HCU varlen kernel had not written. Consume the
returned tensor, copying into the caller-owned output buffer. Preserve support
for in-place implementations returning the output or None and tuple returns.

For the official panda query and unrelated/relevant documents, original raw
scores were approximately -2.08/-2.10. With only this fix, raw scores were
-8.239349/5.254111, identical across three requests. CPU FP32 references from
the supplied nmz23 investigation were -8.1838/5.2650. Normalized fixed scores
were 0.000264/0.994801. Chinese capital-of-France ranking correctly favored
Paris (0.999757). /v1/rerank returned [1, 0]. A batch of 64 returned 64 scores;
maximum raw-score difference from the two-document baseline was 0.042304.
These are sample regressions, not a full benchmark or long-input qualification.
