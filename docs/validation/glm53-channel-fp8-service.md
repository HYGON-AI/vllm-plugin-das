# GLM-5.3 Channel FP8 v0.33 service and accuracy

## Source and scope

Model: GLM-5.3-Channel-FP8-w8a8, CT channel FP8/dynamic token FP8.
Real gfx938/BW1100,8 devices,TP8/PP1/DP1/PCP1,MTP3,default Graph.
Successful user-run source: Core6d95a597b81ebbdb8e5ac4eb561f7b9baf09ff51,
Adapter0240ac52391e7db1bb65cee37bd7f2cd56c7b399,
Plugin2ef17aadea7fa36ead8bcc3973b27ff293bd6833.
Core is the HCU v0.33 branch, not pristine official4ba787ec.
Three source checkouts were linked over installed native binaries;
this does not certify fresh final wheel installs.

## Exact recorded startup command

    /usr/local/bin/python -m vllm.entrypoints.cli.main serve /public/opendas/DL_DATA/llm-models/hygon/GLM-5.3-Channel-FP8-w8a8 --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 --served-model-name default_model --trust-remote-code --attention-backend FLASHMLA_SPARSE --moe-backend aiter --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47 --max-model-len 262144 --max-num-batched-tokens 16384 --max-num-seqs 64

Replace the local model path for your deployment. VLLM_PLUGINS=hcu_adapter.
The paired Adapter and Plugin are required.

## Accuracy command

EvalScope1.15.1, full HumanEval164, seed42, batch8, temperature0,
top_p1,max_tokens30000,timeout6000,reasoning_effort=low.

    evalscope eval --model default_model --api-url http://127.0.0.1:8202/v1 --api-key EMPTY --eval-type openai_api --generation-config '{"timeout":6000,"max_tokens":30000,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"reasoning_effort":"low"}}}' --eval-batch-size 8 --timeout 6000 --limit 164 --work-dir ./eval-output --datasets humaneval --seed 42

| Check | Result |
| --- | --- |
| Loading/service | SERVER_READY; OpenAI requests HTTP200 |
| Default Graph | All8workers completed capture |
| HumanEval |155/164,report accuracy/pass@1=0.9451 (94.51%) |
| Coverage |164/164; no excluded tasks |
| Shutdown | Worker grace timeout/SIGTERM and nanobind leak diagnostics remain |
| Performance A/B | Not run; no speedup claim |
| Long context/tool correctness | Not qualified by short HumanEval |

The final logging-only change uses vLLM info_once per process.23CPU consumer/provider
cases pass, including two real consumer bindings producing one record.
The model score predates this logging-only change; no model rerun is claimed.
Historical24DSA/native cases and36FlashMLA ABI/native cases belong to their
original source combinations, not a rerun against the later Core.

Evidence run:20261203_173853 / EvalScope20261203_174350.
Report SHA256:a8789d7bd24f3f7ace132a3e0cc4044a57380f3a11cea4586d73b65eb7d234b6
Service log SHA256:acbe9c0dd77d6247755934e3dfe0d57f606743c91e8cd9be4b8c193099e7660d
No028 equivalence, clean lifecycle, other topology or installed-wheel acceptance claim.
AI-assisted implementation; human-operated full-model evaluation.

## Review repair after the historical model run

The platform factory now delegates unadmitted GLM configurations and unrelated
DeepSeek MTP to the Core platform entry, retaining platform-specific dispatch.
Checkpoint postprocessing repacks newly loaded raw tensors, copies packed values
into Core's saved Graph-owned parameters and binds quantization/kernel state to
those final owners before Core restores them.

Five CPU production-owner cases pass: three non-admitted dispatch cases,
specialized target/MTP admission, and two checkpoint generations through the
real Core parameter restoration function with stable retained addresses and
updated values. The packing/native factory leaf is doubled on CPU. On the old
source these same tests produce4fail/1pass, including Prepared AITER weights
changed. This does not qualify native packing, GPU Graph replay or public engine
reload. Full model/HumanEval was not rerun after this functional repair.

Strict source/build-wheel package boundary:5pass. Mixed-tier CI contracts:7pass.
Full tests/ci:116run with3failures/2errors. Pristine PR head3d4228e in the same
environment has4failures/2errors, the extra failure is the repaired HCU marker.
The five shared failures are installed-origin/prepared-pair contracts, retained
as baseline failures; no all-CI-green claim is made. An isolated interpreter
control retains those five failures.
