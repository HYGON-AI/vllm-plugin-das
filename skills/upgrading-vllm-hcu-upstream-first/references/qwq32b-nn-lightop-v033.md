# QwQ dense port
Fix028 baseline and separate QwQ shared operators from Kimi/MoE/GDN/MTP-only changes.
Keep official033 Qwen2 model, TP loading axes and Parameters. NN packing after loading must preserve logical shape, QKV/gate-up/row shards, bias, Parameter identity and reload storage; GEMM alone does not validate loading.
Scope LightOp SiLU to admitted QwQ MLPs. Check output-first ABI, fake metadata, compiler/Graph and model gates separately. Keep current official compiled RMSNorm ownership.
Core already documents deepseek_r1 for QwQ: split reasoning from final code before HumanEval. A parser-only offline rescore is not a fresh evaluation.
Preserve each host's backend/KV/prefix recipe and native architecture. Keep startup, scoring, dispatch evidence and clean shutdown separate; do not invent missing historical fingerprints.
See [commands, results and limits](../../../docs/validation/qwq32b-v033/README.md).

## Review follow-up: shared Qwen2 registry

Use the shared qwen2_registry / lazy qwen2_dispatch owner with Distill-Qwen,
not two competing replacements for Core's Qwen2 registration. Each entry point
owns its exact model route and compile factor; retain foreign-owner, policy
and real OS-fork checks. Unrelated models and disabled custom ops instantiate
the actual Core class. Keep the shared source files identical across model PRs.

Run tests/vllm033/test_qwen2_composition.py on each branch and the combined tree
with both publication orders. CPU contracts do not repeat model qualification.

Admission also requires the exact QwQ-32B checkpoint basename plus audited
geometry. A parent directory containing qwq must not admit another Qwen2
checkpoint or reject its LoRA setup. test_qwq_admission_cpu.py covers the real
constructor with only Core allocation isolated, alongside the source negatives.
