# DeepSeek V4.1 multimodal admission

The vLLM Core tree already provides the `DeepseekV41ForCausalLM` multimodal
outer model. It owns the vision tower, image processor, image-span embedding
merge, and the raw image-token path used by the V4.1 MoE router.

The HCU sidecar previously rejected every multimodal model when PCP was
enabled. This revision admits the V4.1 architecture on the existing PCP path.
The older text-only `DeepseekV4ForCausalLM` path remains rejected for
multimodal inputs because it has no validated vision outer model.

## Required service shape

- use a checkpoint whose `config.json` contains the V4.1 vision metadata and
  vision weights
- omit `--language-model-only`
- keep the validated V4.1 PCP topology, currently TP1 and PCP8
- if Layer Split is enabled in a single-node test, omit the KV transfer config.
  In a PD deployment, keep it on the P worker with the existing
  `kv_role="kv_producer"` contract. V4.1 uses the same DSA layer ownership
  and remote-scratch layout in both modes.
- keep `VLLM_USE_V2_MODEL_RUNNER=1`
- use an eager first validation pass

The existing HCU PCP owner is used for the model registry entry. It subclasses
the Core multimodal class and replaces only the language-model decoder
constructors, so the vision tower and multimodal processor remain on the Core
path.

## Scope of this change

The change updates the HCU PCP admission predicates and adds CPU configuration
contracts, including the Layer Split architecture admission. It does not claim
that a particular checkpoint contains vision weights, and it does not add an
image-generation diffusion model. The first hardware validation must therefore
inspect the checkpoint metadata before starting the service.
