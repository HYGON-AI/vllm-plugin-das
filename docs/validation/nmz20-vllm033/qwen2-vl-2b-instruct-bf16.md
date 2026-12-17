# Qwen2-VL-2B-Instruct BF16 on BW1100 TP1

## Configuration and checkpoint

The nmz30 run used physical HCU 7 (gfx938, PCI 0000:05:00.0) and the
BW1100 IFB profile from Cookbook revision
`33b85621bbf70854e5d27b6965b3bf648d41f67c`. It kept BF16, TP1, FLASH_ATTN,
HND, prefix caching, OpenAI chat content, 16384 batched tokens and 64
sequences. Prefetch served the safetensors producer. Both engines used the
native zero-copy `ipc_cache` loader with fallback disabled. The v0.33
runtime resolved HND to LBHNC with 64-token pages and the checkpoint's
32768-token context. [Pinned Cookbook](https://github.com/HYGON-AI/inference-cookbook-das/blob/33b85621bbf70854e5d27b6965b3bf648d41f67c/docs/model-deployment/vllm/qwen2-vl.md#qwen2-vl-2b-instruct-ifb-bw1100-1x-vllm-0281)

The read-only mount matched Qwen publisher revision
`1860c46f12b7449d0f5b426a7474ab715342bc65`. The two shard SHA-256 values
matched the publisher's LFS entries. The shards occupied 4418050768 bytes
and contained 729 BF16 tensors. Their headers and extents agreed with the
index. The config, index, tokenizer files, processor, generation configuration,
and original template matched the corresponding publisher blobs. The text,
image and video chat renders were identical with the default and explicit
no-thinking settings. [Published checkpoint](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct/tree/1860c46f12b7449d0f5b426a7474ab715342bc65)

The run used Core `feacfee7688bbc877beca4210006a859b45272c5`, Adapter
`2b72be0ed3935e3d0a47519168b06ca36802e4c9`, and Plugin
`794a600835c8b5fe7fc381ec8bb0a61362e0cf28`. Core's existing
`Qwen2VLForConditionalGeneration` supplied multimodal processing and model
execution. Adapter supplied platform admission and Plugin supplied
FLASH_ATTN. The selected Core Python files matched the checkout, and both
engine phases mapped the same hashed native runtime files. The evidence
records package origins, the archived Adapter and Plugin payloads, the
container image, and a post-run checkpoint hash verification.

## Live execution

Both engines mapped 705 tensors from the same target daemon with 28 aliases.
The producer's PID, process start times, socket inode and listening kernel
socket inode matched across engine shutdown and restart. Both engines
answered the same arithmetic requests, including the repeated `42` with
the same output token IDs. The Core logs recorded actual PIECEWISE prefill
and FULL decode replay counts of 2 and 6 on the first engine and 10 and 333
after restart. The prefix API and Prometheus recorded 0, 1344, 1280 and 0
cached tokens for owner, repeat, sibling and salted cold requests.

Both images produced the correct color and carried 256 image tokens
apiece. Both videos carried 192 visual tokens apiece. Their sampled inputs
were distinct and the vLLM decoder and Transformers processor preserved
their differing pixel values. The model emitted `Red` for both with the
original question and `Blue` for both with either reversed choices or the
open question. An isolated Transformers BF16 eager CPU reference with 192
visual tokens and the same 228-token original prompts also emitted `Red`
for both videos, with identical output IDs for that pair.

## Quality and disposition

The 16 real no-thinking SSE responses all finished with `stop`. The
original and normalized extractions each scored **9/16** against the
**10/16** gate. The isolated canonical control scored **16/16**. The
independent Transformers BF16 eager CPU text reference scored **8/16**
on the same prompts. It reproduced all seven IPC failures and also missed
HumanEval/15. The prior model-specific disk control scored 9/16. The
current run is blocked by the fixed quality gate and the paired video
behavior. The runtime and reference evidence gives no basis for a
checkpoint-specific IPC, FlashAttention, or Graph patch.

The automatic normalized scorer initially received an empty input directory
because the normalizer wrote to stdout. The run preserves the failed command
and traceback. Redirecting stdout and rescoring the original saved streams
in the isolated scorer recovered the same 9/16 verdict without generation.
The reusable validation script now writes the samples file before scoring.

Both engines exited 0 and the producer exited 241 following deliberate
shutdown. Both final PCI/KFD snapshots recorded HCU 7 at 3 MiB, no target
KFD PID and no remaining owned container process group. The closed socket
and companion lock were removed.

The run directory and manifest are
`task_dir/nmz30-vllm033-2gpu/qwen2-vl-2b-bf16.current` and
`qwen2-vl-2b-instruct-bf16.sha256`.
