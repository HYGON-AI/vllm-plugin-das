# DeepSeek V4.1 multimodal admission

The vLLM Core tree already provides the `DeepseekV41ForCausalLM` multimodal
outer model. It owns the vision tower, image processor, image-span embedding
merge, and the raw image-token path used by the V4.1 MoE router.

Use the v0.33 [Adapter extension](../../adapter_extension/README.md)
(`hcu-vllm-das-plugin`) with `adapter-das` for V4.1 multimodal PCP.
The Adapter runner factory selects a Core PCP manager that accepts V4.1
image inputs. Core constructs the manager before KV cache allocation and
attaches block tables later through `set_block_tables()`.

The repository-root `vllm_hcu` tree is a legacy reference with a different
manager interface. It rejects V4.1 multimodal PCP and V4.1 Layer Split,
including text-only Layer Split on PD prefill workers. The legacy V4.1
attention path cannot restore the owner's history for shared cache slots.
The older `DeepseekV4ForCausalLM` model remains text-only.

## Required service shape

- use a checkpoint whose `config.json` contains the V4.1 vision metadata and
  vision weights
- omit `--language-model-only`
- omit `--enable-prompt-embeds` for V4.1 PCP. Direct prompt embeddings
  require per-shard offsets. Text and image inputs work without this flag.
- use TP1 and PCP8 for standalone multimodal PCP, with or without Layer Split.
  Text-only PCP4 remains available with `--language-model-only`.
- if Layer Split is enabled in a single-node test, omit the KV transfer config.
  In a PD deployment, keep it on the P worker with the existing
  `kv_role="kv_producer"` contract. V4.1 uses the same DSA layer ownership
  and remote-scratch layout in both modes.
- keep `VLLM_USE_V2_MODEL_RUNNER=1`
- use an eager first validation pass

The existing HCU PCP owner is used for the model registry entry. It subclasses
the Core multimodal class and replaces only the language-model decoder
constructors, so the vision tower and multimodal processor remain on the Core
path. Both the regular runner and the W4A8 profiling runner use multimodal
PCP validation with replicated or sharded KV caches. W4A8 profiling keeps its
rank-local padding and workspace calculations.

Core partitions the batch before each rank gathers image embeddings.
When a short continuation leaves a rank with no tokens, Core keeps a
zero-length row for PCP. The V4.1 model state omits this row from image
lookup while preserving the encoder schedule, cache updates, padding and
the original batch for subsequent communication.

## Scope of this change

CPU tests cover the Adapter runner selection, Core manager construction,
and delayed binding of block tables for regular and W4A8 profiling runners,
with and without Layer Split. They also run partitioning and embedding
preparation for all eight simulated ranks with 1–8 tokens remaining.
The cases cover images ending at or crossing token 32768, scheduled and
cached vision outputs, and regular, W4A8 and balanced replay configurations.
Check the checkpoint metadata and vision weights before hardware validation.
