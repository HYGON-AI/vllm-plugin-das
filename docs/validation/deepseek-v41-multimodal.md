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

## Eight-card image comparison

Run [compare_multimodal.py](../../tests/vllm033/layer_split_acceptance/compare_multimodal.py)
inside the v0.33 HCU environment with the matching Adapter and this plugin
installed. Mount the same 1214 Flash W4A8 checkpoint read-only for all runs.
The host must expose all eight cards, `hy-smi` and KFD process information.

```bash
test_script=tests/vllm033/layer_split_acceptance/compare_multimodal.py
# Validate the original PNGs and print the plan without accessing devices.
python3 "$test_script" --model "$MODEL"
# Use a new output directory. Check all eight cards before each mode.
python3 "$test_script" --model "$MODEL" --run --output "$OUT"
```

The script runs four offline engines in order. The W4A8 backend requires
TP1. All modes use EP8, eager execution, DeepGEMM, a 32768-token prefill
budget and greedy decoding. Prefix caching, speculative decoding, static
EPLB and SPF/SLO are off to isolate the comparison. The in-process engine
records scheduler outputs without changing the scheduled work.

| Mode | DP | PCP | KV layout | Scheduling |
| --- | --- | --- | --- | --- |
| dp8 | 8 | 1 | Non-PCP baseline | Sync |
| replicated | 1 | 8 | Replicated | Sync |
| split_sync | 1 | 8 | Layer Split | Sync |
| split_async | 1 | 8 | Layer Split | Async |

- Replay the original synthetic digit card and check for `5993`. A shared
  `5933` result counts as an OCR miss even when all token IDs agree.
- Replay the original text and blue-image requests together. Check the
  expanded prompt ID hashes for all three chat requests and require one
  prefill step containing both 759 and 737 tokens.
- Place a 274-token image at `[32497, 32771)` with one trailing token.
  Require the same request to receive 32768 then 4 tokens and compare its
  first generated token. This raw prompt checks the empty-rank path.

Keep `plan.json`, the per-rank results and `summary.json`. All eight DP
ranks replay the cases. The comparison uses DP rank 0 as the reference
and reports other DP ranks separately to expose baseline variation.
Check that all four modes completed. An interrupted run can have a partial
summary. Missing evidence, wrong answers or token differences return a
nonzero exit status. A difference alone does not establish its cause.
