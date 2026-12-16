# V4 SlimQuant workspace and weight updates

Packed SlimQuant experts require OpenDAS Core with `validate_model_weight_update`
in `reload_weights` (validated baseline `3e7a4fe`). Upstream `4ba787ec` lacks
this preflight and is rejected at construction. Restart the worker to change
these weights; neither checkpoint nor kernel reload is supported.

Before workspace lock, DeepEP auto reserves shared HT scratch and output for
all DP ranks routing every Top-K choice to this rank, including expert padding.
For 8192 tokens per rank, DP8, Top-6 and 32 local experts this budgets 4704 MiB
of reusable BF16 workspace per active lane, not per layer. Account for this
high-water mark when sizing the KV cache; the LL decode capacity is unchanged.
