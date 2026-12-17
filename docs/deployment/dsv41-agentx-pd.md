# DeepSeek V4.1 prefill indexer memory

On an AgentX PCP8 producer, set the logits budget before starting vLLM.
The tested tuning profile uses 128 MiB per worker. Keep the decode role separate.

~~~bash
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
~~~

For the smaller 32 MiB profile, set the variable to 32 and restart the
producer. Check available device memory and wide Top512 output on the target
system before deploying. This profile does not change the framework default.
