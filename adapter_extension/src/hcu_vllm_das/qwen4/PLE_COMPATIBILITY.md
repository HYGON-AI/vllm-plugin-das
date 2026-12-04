# Plugin-owned PLE compatibility

Qwen4Exp PLE tables use this hook with `Qwen4ExpPLEEmbeddingMethod`. Providers
must implement its storage, loading, lookup and dequantization contract for the
selected device or pinned-host path. Explicit `ple_embedding_dtype` settings
take precedence. Registering a quantization format does not by itself implement
these embedding operations or certify a model, device or checkpoint format.

Qwen4Exp PLE also supports compressed-tensors E4M3 tables with static channel
scales. Checkpoint shards may contain both `shard_N.weight` and
`shard_N.weight_scale`; each scale corresponds to one vocabulary row. These
tables use FP32 scale storage and decode lookup results to the activation dtype
before embedding-parallel reduction, on device or through pinned-host UVA.
Split tables are matched against every serialized Linear shard name using the
model's `split_ngram_parts`, including the configuration's ignore rules. All
ignored shards retain BF16 storage; partial ignores or differing weight schemes
are rejected before allocation. This format differs from the existing FP8 table
format with one global scale.

Custom formats can reuse `Qwen4ExpPLEPerRowEmbeddingMethod(storage_dtype)` for
INT8 or E4M3 tables with per-row scales. This method owns storage, resident/UVA
lookup and conversion to activation dtype. The format provider must declare
which tables use it and validate the checkpoint layout; selection alone does
not implement packed expert decoding or a full quantization format.
The explicit `ple_embedding_dtype="int8"` setting selects INT8 row-scaled
storage and requires each serialized row's scale, independent of expert format.
Row-scaled INT8 and channel-FP8 PLE loading currently require the AMD model path;
the NVIDIA loader rejects these methods before allocating the table.


## Pinned-host PLE reload

For Qwen4Exp with CPU-offloaded PLE tables, raw checkpoint reload keeps the
replacement table on the CPU and copies the refreshed values into the original
pinned storage. This preserves existing UVA lookup pointers without allocating
an accelerator-sized copy of the host table. Checkpoint shards outside the local
embedding vocabulary range are validated and discarded before deferred loading;
they still count toward the model loader's reported parameter names.
The same filtering applies to row-sharded weights and scales selected through
the plugin PLE format interface.

Serialized PLE hash buffers (`layer_multipliers`, `ngram_heads_vocab_sizes`, and
`ngram_heads_offsets`) also pass through their tensor weight loaders during
reload. Their refreshed values retain the original tensor storage used by the
captured graph.

This is the model-owned PLE storage path. It does not add reload composition for
the generic CPU parameter offload backends. Other reload restrictions continue
to apply.
