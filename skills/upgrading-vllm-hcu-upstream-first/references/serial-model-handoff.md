# Serial model acceptance and Codex handoff

Use this workflow for the shared vLLM 0.33 HCU upgrade queue. The remote
record is `task_dir/nmz20-vllm033-2gpu/eligible-models-nmz20.tsv`. Read it before
selecting a candidate. Use its priority, pinned Cookbook recipe, readable
checkpoint and matching BW1100 topology. Use at most four idle physical cards.
Record blocked candidates with the observed failure and released device state
so the next conversation can pick an eligible row.

## Quality evaluation with thinking disabled

Use thinking disabled for the current and subsequent queue quality evaluations.
Freeze the no-thinking request settings and verify that actual responses
contain final content with no generated reasoning before scoring. For templates
that unconditionally open a thinking block, use a run-local copy that inserts
an empty, closed thinking block when enable_thinking=false. Retain the original
template, diff, raw SSE and canonical control. Keep any earlier Thinking run
under its original settings. The current queue uses one HumanEval threshold
for all model sizes. Thresholds in historical records describe those runs.

## Reuse a qualified route

- Bind the new run to the exact checkpoint, target and draft architectures,
  quantization scheme, GPU architecture, topology and installed source.
  Check the root and text configurations for both `quantization_config` and
  `compression_config`. Legacy CT checkpoints can declare their real scheme
  under the second key. Inspect safetensors metadata when recorded types and
  names need confirmation.
- When an existing Plugin route matches, reuse its qualified implementation
  and launch profile as a starting point. For example, Qwen3.5 and Qwen3.6
  A3B Channel INT8 on BW1100 TP1 share CT dynamic-token INT8 and 256 routed
  experts with top-8, H2048 and I512. Their explicit Plugin route enables
  `hcu-aiter-int8-moe,qwen3-channel-int8-ipc` and
  `--quantization qwen3-channel-int8-ipc --moe-backend aiter`. Local Plugin
  commit `4275c6074294ec28590d5db9d3a676084cbd1a80` contains the implementation.
  Run strict IPC, feature and quality checks for the new checkpoint.
- Dense Qwen3.5-compatible Channel INT8 can reuse `qwen3-channel-int8-ipc`
  with the Core Triton INT8 linear kernel when the root CT config and shard
  headers confirm static symmetric channel INT8 weights and dynamic symmetric
  token activation. Inspect the MTP branch independently for quantized weights
  and scales. Reuse the dense TP1 route on both the producer and engine. Bind
  target and draft counts to the new checkpoint's engine logs and match the
  existing daemons' PID, start time, and socket identities across restart.
  The daemon logs its send count once per role. Use both engines' mapping
  logs to establish repeat zero-copy loading.
- For dense Qwen3.5-compatible Channel FP8, inspect the root CT contract
  and shard headers before adapting the model. Static channel weights and
  dynamic token activations with a BF16 MTP branch can reuse the dense
  Qwen3.8 TP1 profile and `qwen3-channel-fp8-ipc` on producer and engine.
  Copy the API probe's base request fixture and update the served name and
  port together. Verify each role's mapping count from the new engine logs
  and match it to the producer identities. The on-disk MTP tensor count
  can differ from the draft mapping count when target weights are shared.
- The queue's `service.sh` records the exact preload and serve commands and
  supports an engine-only restart. Start fresh run directories and sockets for
  each checkpoint. Refresh GPU occupancy before allocation and after cleanup.
  Keep the pinned capacity and feature switches when another process uses a card.
- When a recipe pins the KV dtype, pass it in both preload and serve
  arguments. The vLLM 0.33 weight cache key includes `kv_cache_dtype`; a
  producer left at auto cannot serve an explicit `fp8_e4m3` engine with
  fallback disabled. Preserve the mismatch and retry with a fresh socket.
  On BW1100 gfx938, Qwen3-VL-8B Instruct Channel FP8 qualified the pinned
  E4M3/HND FLASH_ATTN path using the stock Instruct template and explicit
  `enable_thinking=false`. Verify reasoning fields and thinking markup in
  the retained streaming output.
- For hybrid prefix caching, read the physical manager page in startup logs.
  Use an exact-token owner, junction and sibling sequence if the text prompt
  lands on a physical boundary. The target's last prompt hash determines the
  usable partial tail. Place the distinct suffixes within the same final
  hash unit and include a salted cold control. With a 2,176-token page and a
  64-token match unit, a common 6,401-token prefix and suffixes of 8, 20 and
  32 tokens produced hits of 0, 6,400, 6,400 and 0. Verify the geometry for
  each new model. See [the hybrid-prefix contract](hybrid-prefix.md).
- Score the ordered HumanEval/0–15 model responses. The queue passes model
  quality at **10/16** correct or higher. The isolated scorer must pass its
  canonical control at **16/16**. Generated text and token differences are
  diagnostic evidence.
  Freeze the prompt and generation settings before sending
  requests. Preserve raw requests, responses, finish reasons and per-task
  scores. Copy the dataset and scripts into a clean run directory and run
  the isolated scorer's canonical control. If the extractor leaves literal
  Markdown fences around valid code, replay every original response under
  the same generic extraction rule and retain both score sets. Record any
  supplemental full-set comparison separately from the queue gate.

## Qwen3-VL with CT channel FP8

Check that the root CT group contains dynamic token FP8 activation and channel
FP8 weights. Verify the checkpoint's visual ignore entries and BF16 vision
tensors before reusing the explicit `qwen3-channel-fp8-ipc` Plugin route.
Core's Qwen3-VL weight mapper translates the vision, text and LM-head names.
An unmodified stock CT linear method can be valid for disk loading yet fail
the producer's processed-weight IPC gate.

An engine can map all checkpoint tensors in strict IPC and still fail the
first decoder warmup. Qwen3-VL DeepStack scratch is mutable process-local
state. Materialize it from a real input device on both the read and write
paths, retaining zero initialization, scheduler capacity and stable replay
storage. Validate decoder FULL and PIECEWISE capture and replay with changed
text, images and video, plus prefix reuse. Apply each Instruct or Thinking
profile's own frozen template and reasoning settings before scoring.

The Core daemon logs the tensor and alias response with `info_once`. For
engine-only restart evidence, compare both consumers' actual mapped tensor
counts to the producer record, and verify the producer start identity and
listening socket across both shutdowns. Verify KFD release for the allocated
card and owned process groups; unrelated host work can start before cleanup.

For sharded Qwen3-VL Thinking checkpoints, verify the weight index against
each shard's safetensors header before starting preload. Match the frozen
recipe's KV dtype in both preload and serve. When the checkpoint template
always opens a thinking block, retain the recipe's reasoning parser and
default, and close an empty block only for requests that disable thinking.
Verify the rendered prompts both ways and exercise both API paths. Keep the
default-thinking request separate from the no-thinking HumanEval SSE cohort.

- For a dense Qwen2 checkpoint using Core's Qwen2ForCausalLM, start with
  native strict IPC and the checkpoint's original ChatML template. Pass
  `enable_thinking=false` for HumanEval and verify no reasoning in the SSE.
  The Cookbook's HND setting resolves to LBHNC on this v0.33 Flash route.
  Check same-prompt output across the engine restart and measure prefix
  hits separately from answer correctness. If a disk control differs under
  concurrent serving, record the per-task changes and schedule comparability
  before attributing the difference to IPC. Record any user-approved
  exception with the actual score and limit it to the named checkpoint.
  For the sharded Qwen2-7B BF16 checkpoint, validate every shard header
  against the weight index and bind the recipe's explicit BF16 KV dtype in
  both processes. An untied output head is part of the mapped weights.
  Qwen2.5-14B Instruct also uses the dense Qwen2 route with an untied
  head. Validate all indexed shard headers and compare daemon tensor plus
  alias counts with both consumers: fused parameter mappings mean the
  mapped tensor count need not equal the indexed checkpoint count. Preserve
  any runtime GEMM fallback warnings with the observed model result.

- On a Docker host, compare KFD PIDs against the producer's host-side
  process group. Resolve the container leader PID through the host's
  `/proc/<pid>/status` namespace PID and check the host PGID in the
  container process listing. Refresh HIP PCI mapping, memory and PID
  membership before each launch. Preserve any failed check and its
  cleanup as part of the evidence.

## Close one model and start the next conversation

1. Check that both engines ran real requests with disk fallback disabled and
   matched the producer's PID, start time and listening socket identities.
   Record active provider, Graph, prefix, target/draft and other recipe
   features, quality results, and GPU release for the owned processes.
2. Update the queue with the run path and local model commit SHA. Keep raw
   evidence and exact launch commands under its run directory. Each repository
   that changed receives its own scoped local commit. For a model that reused
   existing source, commit the acceptance record and its evidence manifest.
3. When resolving an issue, record the reusable fix and its verification in
   this Skill or its relevant reference. After the Plugin changes or acceptance
   record are committed locally, commit the Skill update separately. Put raw
   logs and run-specific values in evidence. Preserve unrelated worktree edits.
4. Upgrade one model per Codex window. After closing its acceptance and
   recording the local commits, open a fresh window for the next eligible model.
   Hand it the
   SSH/container and shared-worktree location, the current Skill path, the queue
   path, the chosen recipe/checkpoint, source and last verified model/Skill SHAs,
   and the latest device-release and evidence status. The new conversation
   starts with fresh GPU checks. This queue uses local commits and leaves
   publishing and review to the user.

## Qwen2.5-VL CT channel INT8

For the Qwen2.5-VL-72B BW1100 TP1 checkpoint, inspect the root CT
configuration and all indexed shard headers. The historical
slimquant_marlin selector conflicts with the actual compressed-tensors
format on v0.33. The explicitly selected qwen25-vl-channel-int8-ipc
Plugin extension accepts this architecture and channel-weight,
dynamic-token INT8 scheme, preserves Core's checkpoint mapping and
quantization execution, and checks the mapped linear layout and KV
state. Verify ignored BF16 visual layers and lm_head for each checkpoint.
Run the target's own strict IPC request and engine restart before broader
validation. In a system-site-packages venv, ensure the candidate's
distribution metadata precedes any older same-name system distribution.
The nmz20 validation exercised one gfx938 card, both Graph modes, image
requests, prefix reuse, a 40,936-token input and HumanEval/0–15. The
long request reached its output cap and the initial socket cleanup needed
a verified companion-lock retry. Keep these outcomes and their source
revisions attached to the run rather than extending the result to other
models or deployments.

## Qwen3-4B Thinking-2507 CT channel FP8

Read the Thinking checkpoint's shard headers before reusing the dense TP1
qwen3-channel-fp8-ipc profile. This checkpoint stores E4M3 channel weights and
BF16 channel scales. Core CT builds FP32 scale parameters during loading, and
the IPC restoration checks the resulting FP32 layout. Check the two dtypes at
their respective stages and record the daemon's mapped tensor and alias counts.

Keep the pinned default-thinking setting. The checkpoint's generation template
unconditionally opens a thinking block. Use the active Qwen3 reasoning parser
and verify that real completions contain separate reasoning and final content.
Freeze the HumanEval output budget before generation, score final content and
preserve finish reasons. A generation that exhausts its budget inside reasoning
has no code to score. Keep the canonical control and the original SSE for the
entire cohort.

For VL Thinking models, verify the completed prompt suffix as well as the
request flag. An empty closed thinking block permits the Qwen3 parser to
stream final content with zero generated reasoning. Keep the prior Thinking
feature probe and the new no-thinking quality results with their own runs.
On migration, verify the installed Plugin entry-point metadata as well as
editable source. An entry point added after installation requires refreshed
distribution metadata even when the checkout already contains its factory.

## Qwen2.5-VL-32B BF16

For the BW1100 TP1 BF16 checkpoint, inspect all indexed safetensors headers
and bind the original multimodal template. The pinned recipe uses E4M3 KV
in both producer and consumer, FLASH_ATTN, chunked prefill and a 32768-token
context. The Core model route qualified strict zero-copy IPC, same-daemon
engine restart, FULL/PIECEWISE Graph, API and Prometheus prefix accounting,
red/blue image inputs, a near-limit long input and the no-thinking HumanEval
gate. Keep those results tied to their recorded build and checkpoint.

A supervisor memory ceiling inherited from a smaller model can reject an
otherwise healthy producer before engine launch. Size that ceiling from the
measured allocation and available device capacity; continue checking every
KFD PID against the owned host process groups and monitoring competition.
Retain the stopped attempt and fresh retry separately. The tested runtime
emitted zlib unbundle and HIP discovery warnings; successful model requests
are not evidence that these warnings or unrelated paths are resolved.

## Qwen3-0.6B BF16

The stock Qwen3 generation template supports `enable_thinking=false` with an
empty closed thinking block. For the pinned BW1100 TP1 BF16 profile, qualify
strict zero-copy IPC with the original template and both consumers, then check
Graph and prefix accounting. The 0.6B serial research gate is 6/16; keep the
separate canonical control at 16/16. This limited gate does not establish
individual answer correctness. The qualified checkpoint answered an additional
2+2 prompt incorrectly in both IPC and same-checkpoint disk controls; retain
both results and matched per-task scores rather than attributing this to IPC.
See `docs/validation/nmz20-vllm033/qwen3-06b.md` for the exact run and scope.

## Qwen3-32B BF16

For the BW1100 TP1 dense Qwen3 profile, validate every indexed shard header
and retain the stock template, index and weight hashes. Bind the recipe E4M3
KV dtype to both preload and consumer, then check strict zero-copy IPC,
engine-only restart, FULL/PIECEWISE Graph, prefix accounting, Hermes tool
choice and the default Qwen3 reasoning parser independently of no-thinking
HumanEval. A default-thinking completion may exhaust a small output cap even
when reasoning and final fields are separated; retain its finish reason and
use a separately recorded adequate-budget probe. See
`docs/validation/nmz20-vllm033/qwen3-32b.md` for the qualified build and scope.

## Qwen3-4B BF16

For the BW1100 TP1 dense Qwen3-4B recipe, validate every indexed BF16 shard
header and retain the stock template, weight hashes and exact recipe. Its
pinned KV dtype is the runtime default; match it in producer and consumer.
Qualify strict zero-copy IPC and the same daemon across engine restart, then
exercise FULL and PIECEWISE Graph, API and Prometheus prefix accounting,
Hermes tool choice and default Qwen3 reasoning independently of no-thinking
HumanEval. The serial research gate is 14/16 and isolated canonical control
is 16/16. Preserve individual quality failures even when the aggregate gate
passes. See `docs/validation/nmz20-vllm033/qwen3-4b.md` for the qualified
build, evidence and scope.

## Qwen3-VL-2B-Instruct BF16

For the BW1100 TP1 BF16 recipe, bind the single safetensors checkpoint,
original multimodal template and explicit prefetch on the producer. Check
strict zero-copy IPC and the same daemon across engine restart, both Graph
modes, prefix accounting and image/video requests. The 2B research gate is
6/16; the isolated canonical control remains 16/16. Retain every SSE, finish
reason and failed task even when the gate passes. A default-template probe
should be separate from no-thinking quality. See
`docs/validation/nmz20-vllm033/qwen3-vl-2b-instruct.md` for the tested scope.

## Qwen3-VL-2B-Thinking BF16

For the BW1100 TP1 BF16 Thinking recipe, freeze the single checkpoint and
original template, and use producer prefetch. The original template opens a
thinking block unconditionally; retain default thinking and use a run-local
empty closed block only for disabled-thinking requests. Check both rendered
modes, strict zero-copy IPC and the same daemon across engine restart, FULL
and PIECEWISE Graph, prefix accounting, image/video and separate thinking
probe. The 2B quality gate is 6/16 with a 16/16 isolated canonical control.
Preserve each SSE, finish reason and failure. See
`docs/validation/nmz20-vllm033/qwen3-vl-2b-thinking.md` for the tested scope.

## Qwen3-VL-32B-Instruct BF16

For the BW1100 TP1 dense BF16 profile, validate every indexed safetensors
header and freeze the original template, weight hashes and recipe. Bind E4M3
KV on producer and consumer and use producer prefetch. Qualify strict IPC and
same-daemon engine restart, FULL and PIECEWISE Graph, API and Prometheus
prefix accounting, and image/video requests. The larger-model no-thinking
HumanEval/0–15 gate is 14/16, with a separate isolated 16/16 canonical
control. Retain individual failures even when the aggregate gate passes. See
`docs/validation/nmz20-vllm033/qwen3-vl-32b-instruct.md` for the tested scope.

## Qwen3-VL-4B-Instruct BF16

For the BW1100 TP1 BF16 recipe, validate indexed shard headers and freeze the
original template, index, weights and recipe. The recipe uses the default KV
dtype; match producer and consumer and use producer prefetch. Qualify strict
zero-copy IPC and same-daemon engine restart, FULL and PIECEWISE Graph, API
and Prometheus prefix accounting, and image/video requests. The no-thinking
HumanEval/0–15 research gate is 14/16 with a separate isolated 16/16 canonical
control. See `docs/validation/nmz20-vllm033/qwen3-vl-4b-instruct.md` for the
qualified build and evidence.

## Qwen3-VL-4B-Thinking BF16

For the BW1100 TP1 BF16 Thinking recipe, validate both indexed shard headers
and freeze weights, original multimodal template, index and recipe. Use producer
prefetch and the same default KV dtype on producer and consumer. The original
template opens a thinking block; verify default reasoning separately and use a
run-local empty closed block for disabled-thinking quality requests. Qualify
strict zero-copy IPC and same-daemon engine restart, FULL and PIECEWISE Graph,
API and Prometheus prefix accounting, and image/video requests. The 4B serial
HumanEval/0–15 research gate is 14/16, with a separate isolated canonical
control at 16/16. Retain individual failures and SSE finish reasons. See
`docs/validation/nmz20-vllm033/qwen3-vl-4b-thinking.md` for the tested scope.

## Qwen3-VL-8B-Instruct BF16

For the BW1100 TP1 BF16 profile, validate all four indexed shard headers and
freeze the original template, index, weights and recipe. Bind the recipe's
E4M3 KV dtype to both producer and consumers and use producer prefetch.
Qualify strict zero-copy IPC and same-daemon engine restart, FULL and
PIECEWISE Graph, API and Prometheus prefix accounting, and image/video
requests. The no-thinking HumanEval/0–15 research gate is 14/16 and the
isolated canonical control is 16/16. Retain every SSE, finish reason and
individual failure. See `docs/validation/nmz20-vllm033/qwen3-vl-8b-instruct.md`
for the tested build and evidence.

## Qwen3-VL-8B-Thinking BF16

For this BW1100 TP1 BF16 Thinking profile, verify all four shard headers
against the index and freeze weights, original template and recipe. Bind E4M3
KV to both producer and consumer and use producer prefetch. The original
template opens a thinking block: keep default reasoning and use a run-local
empty closed block when thinking is disabled. Verify both rendered modes and
real API responses separately. Qualify strict zero-copy IPC, same-daemon
engine restart, FULL and PIECEWISE Graph, API and Prometheus prefix accounting,
and image/video requests. The no-thinking HumanEval/0–15 gate is 14/16 and
the isolated canonical control is 16/16. Preserve each SSE, finish reason and
individual failure. See `docs/validation/nmz20-vllm033/qwen3-vl-8b-thinking.md`
for the tested build and evidence.

## Qwen3.8-27B BF16

For the BW1100 TP1 dense BF16 recipe, validate all indexed shard headers and
freeze the original template, index, weights and recipe. Bind E4M3 KV on both
producer and consumer, use prefetch and retain MTP3. Qualify strict zero-copy
IPC and the same target and draft daemons across engine restart, FULL and
PIECEWISE Graph, API and Prometheus prefix accounting, tool choice, image and
video requests, and default reasoning separately from no-thinking HumanEval.
The larger-model research gate is 14/16 with an isolated 16/16 canonical
control. See `docs/validation/nmz20-vllm033/qwen38-27b-bf16.md` for the
qualified build and scope.

## Gemma-4-31B-it BF16

For the pinned BW1100 TP2 recipe, verify both indexed checkpoint shards and
freeze the stock template and weights. Keep TRITON_ATTN, prefix caching,
Gemma4 tool and reasoning parsers, the 16384-token batch budget, 64 sequences,
and image/video limits 1/0. The stock template defaults to thinking disabled;
validate explicit thinking separately. Qualify both ranks with strict IPC and
the same daemon across engine restart, FULL and PIECEWISE Graph, API and
Prometheus prefix accounting, tool choice and changed-image requests. The
larger-model no-thinking HumanEval/0–15 research gate is 14/16, with an
isolated 16/16 canonical control. See
`docs/validation/nmz20-vllm033/gemma4-31b-it.md` for the tested build and scope.


## Qwen2-72B-Instruct BF16

For the BW1100 TP2 dense Qwen2 recipe, verify all 37 indexed shard headers,
freeze the original ChatML template and weight hashes, and bind E4M3 KV on
both producer and consumer. The tested gfx938 route used FLASH_ATTN with
LBHNC, strict IPC, same-daemon engine restart and FULL/PIECEWISE Graph. Both
ranks mapped 884 tensors and the daemons reported 79 aliases per rank. The
no-thinking HumanEval/0–15 gate was 16/16 with isolated canonical 16/16.
API and Prometheus prefix counts matched 0/1344/1280/0. Preserve the
observed cold/warm output difference (`Garden.` versus `garden`) separately
from prefix counts; it was reproduced and no disk control was run. See
`docs/validation/nmz20-vllm033/qwen2-72b-instruct.md` for evidence and scope.

## Qwen3-VL-2B-Instruct CT channel FP8

For the BW1100 TP1 2B Instruct checkpoint, verify the shard header against
the index and inspect tied embeddings before requiring a separate LM head.
The tested checkpoint has BF16 vision and tied BF16 embeddings, channel FP8
text weights and dynamic token FP8 activation. Reuse the explicit
`qwen3-channel-fp8-ipc` route only after checking that contract. Keep the
original Instruct template, producer prefetch, strict IPC and same-daemon
restart, both Graph modes, API and Prometheus prefix counts, and changed image
and video requests. The no-thinking 2B HumanEval/0–15 gate is 6/16 and the
isolated canonical control is 16/16. Test the default template separately
and retain all SSE, finish reasons and individual failures. See
`docs/validation/nmz20-vllm033/qwen3-vl-2b-instruct-channel-fp8.md`.

## Qwen3-1.7B BF16

For the pinned BW1100 TP1 dense Qwen3 profile, validate both indexed BF16
shards and freeze the weight, index, original template and recipe bytes.
The recipe uses default KV dtype; match producer and consumer. Qualify strict
zero-copy IPC and same-daemon restart, FULL and PIECEWISE Graph, and API and
Prometheus prefix accounting. Test default thinking separately from frozen
no-thinking SSE quality. The 1.7B research gate is 6/16 and isolated
canonical control is 16/16. Retain individual failures even on aggregate
pass. See `docs/validation/nmz20-vllm033/qwen3-17b.md` for the tested scope.

## Qwen3-14B BF16

For the pinned BW1100 TP1 dense Qwen3-14B profile, validate all eight indexed
BF16 shards and freeze the original template, index, weights and recipe. Bind
E4M3 KV to both producer and consumer. Qualify strict zero-copy IPC and the
same daemon across engine restart, FULL and PIECEWISE Graph, API and
Prometheus prefix accounting, Hermes tool choice and default reasoning
separately from no-thinking HumanEval. The larger-model research gate is
14/16 and isolated canonical control is 16/16. Preserve individual failures
and SSE finish reasons. See `docs/validation/nmz20-vllm033/qwen3-14b.md`
for the tested build and evidence.

## Qwen3-ASR-1.7B BF16

For the pinned BW1100 TP1 recipe, verify both BF16 shard headers against the
index and freeze the original template, tokenizer, weights and recipe. Keep
FLASH_ATTN and the recipe's disabled prefix cache. Qualify strict zero-copy
IPC with fallback disabled, the same producer across engine restart, both
Graph modes and real transcription. Audio resampling can require isolated
soundfile and PyAV; verify the actual decoder and retain dependency hashes.
Use frozen labeled speech, normalization, WER/CER gates and an independent
scorer control. Compare the same inputs with a separately disk-loaded service
and preserve every response and per-sample difference. A small bilingual
speaker sample is a research gate, not full multilingual qualification. See
docs/validation/nmz20-vllm033/qwen3-asr-17b.md for the tested scope.

## Qwen3-ASR-1.7B-hf BF16

For the BW1100 TP1 Hugging Face checkpoint, verify the single BF16
safetensors header, absence or presence of an index, and the original
configuration and template before reusing the ASR route. Keep FLASH_ATTN
and disabled prefix caching. Qualify fallback-disabled IPC, same-daemon
engine restart and both Graph modes. Freeze a labeled bilingual speech cohort,
WER/CER thresholds and scorer controls before generation; compare the same
samples with the same-checkpoint disk route. Preserve raw differences even
when aggregate gates pass. Verify isolated audio decoder package paths and
hashes. See `docs/validation/nmz20-vllm033/qwen3-asr-17b-hf.md` for the
tested checkpoint and limited research scope.

## Qwen3.5-0.8B BF16

For the pinned BW1100 TP1 BF16 profile, verify the single indexed checkpoint
shard and freeze the original template, metadata, weights and recipe. Match
the default KV dtype for producer and consumer, retain MTP3, and qualify
strict zero-copy IPC and the same daemons across engine restart. The tested
text route exercised FULL and PIECEWISE Graph and API/Prometheus prefix
accounting; the physical page was 576 tokens and the match unit 64. The
no-thinking HumanEval/0–15 research gate is 6/16 with isolated canonical
control 16/16. The stock template defaults to thinking disabled. Preserve each
SSE, finish reason and individual failure. This text recipe qualification did
not test explicit thinking, tool calls, images or video; do not infer those
capabilities from it. See `docs/validation/nmz20-vllm033/qwen35-08b-bf16.md`.


## GLM-4-32B-0414 BF16

For the BW1100 TP1 dense GLM-4 recipe, verify every indexed BF16 shard
and freeze the original template, checkpoint and recipe. Use HND with
FLASH_ATTN and prefix caching; on the qualified v0.33 runtime the effective
layout was LBHNC. The stock template has no thinking block. Qualify strict
zero-copy IPC and same-daemon engine restart, both Graph modes, API and
Prometheus prefix accounting and no-thinking HumanEval/0–15. The larger-model
research gate is 14/16, and the isolated canonical control is 16/16. Preserve
individual failures and SSE finish reasons. Keep metadata checksum lists
immutable after freezing: changing only their path spelling still invalidates
a list-file digest and requires an explicit retained reconciliation. See
docs/validation/nmz20-vllm033/glm4-32b-0414-bf16.md for the tested scope.

## DeepSeek-R1-Distill-Llama-70B BF16

For the BW1100 TP2 Llama distill recipe, the Transformers v5 local
`AutoTokenizer` can replace the ByteLevel pipeline despite the checkpoint
declaring `LlamaTokenizerFast`. Verify round trips and token IDs against the
original `tokenizer.json` through vLLM's actual tokenizer entry point. Use a
separate tokenizer directory with the original bytes and an explicit generic
`TokenizersBackend` class. Keep the weight checkpoint and template evidence
with the run.

A closed think block can produce correct SSE while stock nonstream extraction
places final-only text into reasoning. Check the two API forms separately.
When using the qualified closed-prompt parser plugin, pass its absolute file
path and verify the default reasoning path separately. On this checkpoint a
closed block alone still produces thinking in code tasks. The qualified
HumanEval request opts into an opening Python fence in the assistant prompt.
Preserve the original failed requests along with the matched prefill SSE and
reconstruct only the supplied formatting for scoring. See
`docs/validation/nmz20-vllm033/deepseek-r1-distill-llama-70b.md`.

## Qwen3.8 Flash Next Mixed W4A8 paired retest

The checkpoint declares SlimQuant in root and text `compression_config`.
Keep BW1100 TP1 DP2 EP, AITER, E4M3, Engram CPU offload with DP sharing
and MTP3. Qualify strict IPC for both target and draft roles on both ranks.
Compare producer and consumer Engram host mapping inodes on the same rank
and retain both sets after an engine-only restart. Runtime tensor counts
can differ from a historical build. Match both engines against their live
producer and keep both build records.

Measure 64-token fine-grained hits against the actual 3200-token physical
page and cross-check API counts with Prometheus. Retain identical-prefix,
extension and salted cold outputs separately from hit accounting. The
paired run passed 160/164 with real disabled-thinking SSE and 16/16 on the
queue slice. Warm and cold probe outputs differed. See
`docs/validation/nmz20-vllm033/qwen38-flash-next-mixed-w4a8.md`.

## Qwen3-235B Channel FP8 TP4

On BW1100, the pinned four-card recipe uses AITER and channel FP8 with E4M3
KV. The Qwen3 MoE TP4 Plugin route admits 128 experts, H4096 and local
intermediate 384. Keep the canonical channel-weight layout across preload
and consumer restoration and validate the actual vendor selection. For the
qualified checkpoint, both consumers mapped 1602 tensors and 187 aliases
per rank from the same four producer sockets across engine restart. The
no-thinking HumanEval/0–15 result was 16/16, with isolated canonical 16/16.
See `docs/validation/nmz20-vllm033/qwen3-235b-channel-fp8-tp4.md`.

## Qwen3-Next-80B BF16 TP4

The pinned BW1100 TP4 recipe selects Triton unquantized MoE and FLASH_ATTN
with E4M3 KV. Its model-configured context length was 262144. For this
checkpoint, both strict IPC consumers mapped 736 tensors and 251 aliases
per rank from the same producer across engine restart. The no-thinking
HumanEval/0–15 score was 16/16 and isolated canonical control was 16/16.
The hybrid cache used a 576-token physical page and repeat-prefix hits
matched the API and Prometheus metrics. The Cookbook cascade-attention
disable flag has no effect in vLLM 0.33. See
`docs/validation/nmz20-vllm033/qwen3-next-80b-bf16-tp4.md`.

## Qwen3-235B BF16 EP4 AITER IPC

The gfx938 TP4/EP4 route uses AITER with 32 of 128 experts per rank, H4096,
I1536 and top-8 routing. Core supplies its binary expert mask to the public
provider. Keep the BF16 expert weights in the checkpoint layout across
producer and consumer, and qualify configuration-specific IPC admission.
Confirm rank-local expert counts, producer socket identities and both
consumers' mapping counts. Device coverage should exercise all expert
partitions and Graph replay with changed inputs.

On a shared host, prefer a group that stays idle across repeated samples
when earlier launches met transient competition. Query the HIP ordinals
in one process for the selected visibility mask, cross-check PCI addresses,
and refresh VRAM and KFD after the probe exits. A Bash supervisor waiting
for health should use an asynchronous child and the interruptible `wait`
builtin so a competition signal can trigger cleanup before health times
out. Capture KFD and ownership evidence when competition appears. If the
first teardown snapshot shows memory still allocated, verify the host
process groups and save a second VRAM and KFD snapshot before handing off.

See `docs/validation/nmz20-vllm033/qwen3-235b-instruct-2507-bf16-ep4.md`.

## Qwen3.5-122B-A10B Channel FP8 TP4

Match the served checkpoint to the publisher's file sizes and SHA-256
digests. Some shared copies omit the publication suffix in the directory
name. Verify every indexed name, safetensors header and data extent. This
export's index metadata reports the original BF16 byte total. Use the
validated shard bytes to measure the FP8 payload. Render the original
embedded chat template in default and disabled-thinking modes.

The target stores fused routed expert weights and scales. MTP stores
per-expert FP8 weights and FP32 scales with a BF16 shared gate. Confirm both
loader paths and both IPC roles. The gfx938 TP4 route uses 256 routed experts,
hidden size 3072, rank-local intermediate size 256 and top-8 routing. Keep
the canonical CT tensors in producer and consumer. The installed AITER
automatic query can return a shuffled MOE_C plan despite a raw layout
request. On v0.36, query automatically first. Only request the qualified
raw Triton plan if the automatic plan would reorder these IPC weights.
Verify the actual vendor plan, component numerics and changed-input Graph
replay before validating target and MTP in the full service.

Keep FLASH_ATTN, E4M3 KV, MTP3 and the v0.33 public hybrid prefix controls.
Confirm the effective physical page and 64-token match unit before the
owner, junction, sibling and salted cold requests. Record both IPC mapping
counts per rank and the same socket and process identities across the
engine-only restart. Verify prefill and decode Graph use and MTP acceptance
from real requests. Keep the isolated HumanEval canonical control and the
raw disabled-thinking SSE cohort.

If RCCL fails in hipHostMalloc before the first IPC map, preserve the stack
and check the rank processes and GPU release. Retry with RCCL INIT and ENV
logging to bind the same provider and track initialization. Treat successful
retry as recovery and retain the original transport failure for diagnosis.
On a shared host where the combined SMI PID query stalls, use KFD sysfs
per-process VRAM counters and queue GPU IDs, map the KFD topology through
PCI to physical indices, and verify owner NSpid, start time and host PGID
against docker top.

See `docs/validation/nmz20-vllm033/qwen35-122b-a10b-channel-fp8-tp4.md` for
the qualified run and evidence.

## Qwen3.5-122B-A10B BF16 TP4/EP4

Verify Qwen's published shard sizes and LFS SHA-256 digests and the original
config, index and chat template. The target packs gate/up and down experts
into fused BF16 tensors. The one-layer MTP checkpoint stores separate BF16
gate, up and down tensors for all 256 experts. Check both loader paths.

For the pinned BW1100 recipe, Core places 64 of 256 experts on each of four
ranks with a full 1024-wide intermediate dimension, hidden size 3072 and
top-8 routing. Use Adapter's gfx938 unquantized AITER compatibility provider
and its configuration-specific raw IPC admission. Check the installed
vendor planner with a 257-entry mask, which includes Core's sentinel slot.
Compare all four masked expert partitions with independent FP32 math and
replay Graph with changed input. Preserve the selected vendor plans and the
actual model's AITER and expert-placement logs.

Keep FLASH_ATTN, E4M3 KV, MTP3, the public shared-prefix checkpoint flag and
the 64-token match unit. Check both target and draft maps per rank, the same
eight live producer identities across engine-only restart, and real prefill
and decode Graph runs. Bind the Mamba page to live EngineCore cache group
sizes. In the qualified run it was 2176 tokens. Match the owner, junction,
sibling and salted cold API counts to Prometheus. Keep raw no-thinking SSE
and the independent canonical control.

See `docs/validation/nmz20-vllm033/qwen35-122b-a10b-bf16-ep4.md`.

## Qwen2-VL-2B-Instruct BF16

The pinned BW1100 TP1 recipe uses Core's native Qwen2-VL and weight IPC.
Keep the publisher template, BF16, FLASH_ATTN, HND configuration and
prefix caching. Apply safetensors prefetch to the producer and use strict
zero-copy IPC for both engines. Match the publisher's LFS hashes and
indexed BF16 headers. v0.33 resolves the HND route to LBHNC with 64-token
pages. Compare producer PID, birth time and both socket identities across
the real engine restart, and collect actual PIECEWISE and FULL replay stats.

For video checks, confirm distinct decoded and processed input bytes,
actual visual-token counts, and a paired response under the same question.
Preserve the original pair when reversing answer order or using an open
question. If both clips yield the same color, run an independent BF16
eager reference with matching prompt length and sampled video tokens.
The publisher checkpoint reproduced the original video failure on
Transformers CPU. Keep this evidence with the raw no-thinking HumanEval
scores and the isolated canonical control. A format-only normalization
replay should redirect the normalizer's stdout into the isolated scorer's
samples file and rescore the saved streams. The fixed qualification
remains blocked when the end-to-end quality gate or paired video probe fails.

See `docs/validation/nmz20-vllm033/qwen2-vl-2b-instruct-bf16.md`.
