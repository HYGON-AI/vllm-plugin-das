# V4 mixed / FP8 coactivation contract

The mixed SlimQuant and pure Channel-FP8 checkpoints have different quantization
owners. Their optional extensions share one ModelRegistry publication and one
Adapter runner factory through dsv4_registration, rather than replacing each
other's entries. Health checks retain exact entry/factory identities; a foreign
owner or partially failed publication still requires a process restart.

The shared Core-derived main/draft model wrappers enable lookup-only scale
aliases only for actual HcuDSV4SlimQuantConfig or HcuDSV4ChannelFP8Config instances.
Other V4 quantization configurations keep the Core loader. Runner selection also
requires the matching quant config, V4 model type and deepep_auto backend.
DSpark graph/AG-RS scopes accept both actual config classes without importing an
absent peer provider. Independent packages publish only available lazy quant
providers; the two model entry points stay distinct.

Keep both transport requirements: FP8 build_auto_kernel and ChannelFP8AutoKernel
remain available with lazy FP8 leaf imports, while HT capture uses the shared
Core breakable boundary. LL FULL capacity is checked independently of larger
PIECEWISE buckets. Non-speculative LL capacity is max_num_seqs.

Tests: test_dsv4_coactivation.py uses real Adapter activate_extensions, lifecycle,
Core ModelRegistry/config schema and Adapter runner registry. It covers each
extension alone, both activation orders, repeat publication, both quant routes,
DSpark selection, unrelated-model fallback and foreign-owner refusal. Runner
construction and model constructor leaves are CPU doubles; this does not execute
native kernels. Set HCU_DSV4_PEER_SOURCE to the other PR's adapter_extension/src
for the two-branch source integration test, or use the merged package directly.

Keep shared product files identical on PRs 654 and 662 and merge both fixes.
Historical model scores qualify their frozen original sources, not this revised
publication. Repeat original-command serving, Graph and full HumanEval before
claiming the revised combination has end-to-end device qualification.

When merging newer v0.33 forward-pool wiring, retain the lazy per-checkpoint
additional-config registrations in bind_ct_w4a8 and call the shared
_bind_dsv41_megamoe_forward_pool helper once. Do not restore a second inline
post-load owner. test_activation_discovery covers both provider-presence flags
and repeat binding; these CPU checks do not qualify native model execution.
