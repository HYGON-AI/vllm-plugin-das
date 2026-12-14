# Qwen2.5-VL-72B W8A8 on nmz20

The BW1100 gfx938 TP1 run used checkpoint hygon/Qwen2.5-VL-72B-Instruct-quantized.w8a8, 16 safetensors shards, BF16 visual weights and CT INT8 channel weights with dynamic token activations. Core 48fe50c9abad444a504bd22c8e361cee44e247f8 was loaded through the recorded Python overlay and Adapter was 6815fcdc11505675dc94263438df58a2eb07df8c. The Plugin candidate is this commit. Container image was sha256:6129f18f77c865a1237ee23cc2ce93b896184a469ce962d9333c52eb0a53a6e0.

The pinned Cookbook commit is 33b85621bbf70854e5d27b6965b3bf648d41f67c, lines 362–380 of docs/model-deployment/vllm/qwen2.5-vl.md. The historical slimquant_marlin option failed ModelConfig validation against the checkpoint's compressed-tensors configuration. The scoped qwen25-vl-channel-int8-ipc extension preserves Core CT scheme selection, model mapping and Triton INT8 execution while restoring the checked postprocessed tensors and KV scale state. Its Python contract tests passed 3/3.

Both TP1 engines used zero_copy with fallback=false, mapping 1,533 tensors and 79 aliases from the same daemon PID 514464, start tick 70876367 and socket. They returned real changed-input arithmetic responses. Both used FULL and PIECEWISE Graphs. FLASH_ATTN, E4M3 KV, HND, prefix caching, chunked prefill, 40,960 max model length, 16,384 batched tokens and 64 sequences were enabled. The producer used safetensors prefetch.

Red and blue image requests returned the expected colors. Prefix owner/sibling/cold requests returned cached token counts 0/3136/0. A 40,936-token request returned an answer beginning with 42 after 409 seconds. Its 16-token generation limit ended the response with length, so its trailing text was truncated.

The isolated HumanEval/0–15 score was 15/16 with all 16 SSE finish reasons stop. The canonical control passed 16/16. Task 10 failed its assertion. Extraction audit found no same-line fence requiring rescoring.

Both engines exited 0. The producer exited 241 after SIGTERM. Initial cleanup exited 1 because its socket lock remained; a verified cleanup retry removed the owned lock and directory. Card 3 returned to 2 MiB and no KFD PID remained. Engine shutdown emitted nanobind reference-count warnings.

Evidence is under task_dir/nmz20-vllm033-2gpu/qwen25-vl-72b-w8a8-candidate.KQjkQb. Prior failed original-recipe and stock CT IPC preflights are under task_dir/nmz20-vllm033-2gpu/qwen25-vl-72b-w8a8.M9IVXu. The first candidate's extension discovery failure is under task_dir/nmz20-vllm033-2gpu/qwen25-vl-72b-w8a8-candidate.njpdra.
