# QwQ-32B HCU vLLM 0.33
Core and Adapter production code are unchanged. Reuse Core Qwen2, checkpoint/TP loading, Attention/cache ownership and deepseek_r1 reasoning parser.
028 baseline52c7bf4: NN layout3e119f0; LightOp SiLU cf25784/09d56cd/d30e90c/de83182.
Plugin retains logical [N,K] Parameters and official QKV/gate-up/row sharding; post-load physical [K,N] backing feeds NN matmul/addmm. Preserve Parameter identity, bias and reload semantics.
A private QwQ MLP subclass invokes LightOp SiLU with custom-op/fake registration. Admission: QwQ path, Qwen2, H5120/I27648/L64/Q40/KV8, BF16, no quantization/LoRA/batch-invariant. Other Qwen2 configurations retain Core behavior. VLLM_HCU_USE_CUSTOM_OPS=0 retains the official target path.
Keep existing official compiled RMSNorm policy; no028 opaque compiled RMS override.

## Real model evidence
|Host/run|Configuration|Startup|HumanEval|
|---|---|---|---|
|nmz10,20261209_153720|TP2,FLASH_ATTN,fp8_e4m3,prefix enabled|passed|160/164,97.56%|
|811,20261209_153953|TP2,FLASH_ATTN,auto KV,prefix disabled|passed|159/164,96.95%|

Both: EvalScope1.15.1,164 tasks,batch8,seed42,temperature0,top_p1,max_tokens30000,deepseek_r1.
Commands, reports/configs, runtime receipts and startup/exit tails are retained in each host directory as redacted copies.
`[PRIVATE_PATH_NNN]` and `[PRIVATE_IP]` replace environment-specific paths and
private addresses; configure the local model path before using a command.
Model parameters, source revisions, historical scores and failure diagnostics
are retained. Unredacted evidence remains outside this repository. Redaction
does not rebind historical runs to later source or remove earlier Git objects;
history rewriting requires a separate coordinated maintenance action.
Core3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d; Adapter nmz10=2a6f61963edd08ea9a3ec8b80c218a830db7dce4,811=8b6ee254b0fd23c7e9db06f34e370769198a9397; Plugin3be4954 plus local candidate changes. Submission base0223ab6.
Historical runs lack dirty-source/model byte fingerprints and per-call dispatch traces. Prepared-source hashes collected now do not retrospectively bind those runs. A separate real host bootstrap check confirms extension ACTIVE and ModelConfig resolves HcuQwQForCausalLM; it is not a GPU execution test.
The two host recipes are not a numerical/performance A/B. No performance benefit or standalone vendor/changed-input GPU Graph qualification is claimed.
nmz10 logs contain post-evaluation AsyncLLM output-handler errors and nanobind leaks; exit evidence is preserved and clean shutdown is not declared passed.

## Reproduction and checks
Use nmz10/command.sh or811/command.sh. Official Core docs/features/reasoning_outputs.md lists --reasoning-parser deepseek_r1 for QwQ. Without it thinking may be scored as Python. Earlier37.20% and offline96.34% parser rescore are not these fresh results.
Evaluation: evalscope eval --model default_model --api-url http://127.0.0.1:8202/v1 --api-key EMPTY --eval-type openai_api --datasets humaneval --generation-config '{"temperature":0,"top_p":1,"max_tokens":30000,"timeout":6000}' --eval-batch-size 8 --timeout 6000 --limit 164 --seed 42 --work-dir ./qwq-accuracy
CPU layout/bias/reload and ABI tests4 passed. Provider-free QwQ tests are wired into source CI; native leaves are doubled in CPU ABI tests and do not qualify device math.

## Fork activation regression

PR #644's follow-up fixes child-process activation after the parent has already
published the QwQ registry entry and compile-factor getter. The child reuses the
inherited publication only when the registry object, entry object, and getter
still match their recorded owners. Foreign replacements or removals remain
fatal; activation failures remain latched rather than triggering repair.

`tests/vllm033/test_qwq_activation_cpu.py` exercises the production activation
module with the real Adapter lifecycle, OS fork, and doubled Core registry/env
objects. It covers repeated activation, master-switch on/off, first publication
in a child, inherited failures, and foreign ownership before or after publication.
Run it in a Python environment with the Plugin and Adapter importable:

```bash
python -m pytest -q tests/vllm033/test_qwq_activation_cpu.py
```

These are CPU lifecycle checks, not a new model/device accuracy run. The prepared
source hashes above remain a historical snapshot from before this follow-up.
