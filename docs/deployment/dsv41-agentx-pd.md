# DeepSeek V4.1 prefill indexer memory

On an AgentX PCP8 producer, set the logits budget before starting vLLM.
The tested tuning profile uses 128 MiB per worker. Keep the decode role separate.

~~~bash
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
~~~

For the smaller 32 MiB profile, set the variable to 32 and restart the
producer. Check available device memory and wide Top512 output on the target
system before deploying. This profile does not change the framework default.

## Layer Split compressor projection

The fixed eight-way Split-K interface is limited to 256 input rows, including
replay padding. Larger projections use the original implementation by default.
Set `VLLM_HCU_DSV41_COMPRESSOR_PREFILL=1` on a qualified prefill producer to
enable the separate Adapter prefill API. This requires active prefill pages
and a compatible Adapter. The custom-op master and compressor switches still
apply. The opt-in permits different FP32 accumulation orders with hipBLASLt
or single-stage Triton, including during graph capture. Check identical
prefixes across 256 and 257 rows for projection error, KV bytes and Top512
membership on the deployment hardware before enabling it.
