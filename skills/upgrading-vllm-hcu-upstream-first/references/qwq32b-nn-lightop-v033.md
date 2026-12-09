# QwQ dense port
Fix028 baseline and separate QwQ shared operators from Kimi/MoE/GDN/MTP-only changes.
Keep official033 Qwen2 model, TP loading axes and Parameters. NN packing after loading must preserve logical shape, QKV/gate-up/row shards, bias, Parameter identity and reload storage; GEMM alone does not validate loading.
Scope LightOp SiLU to admitted QwQ MLPs. Check output-first ABI, fake metadata, compiler/Graph and model gates separately. Keep current official compiled RMSNorm ownership.
Core already documents deepseek_r1 for QwQ: split reasoning from final code before HumanEval. A parser-only offline rescore is not a fresh evaluation.
Preserve each host's backend/KV/prefix recipe and native architecture. Keep startup, scoring, dispatch evidence and clean shutdown separate; do not invent missing historical fingerprints.
See [commands, results and limits](../../../docs/validation/qwq32b-v033/README.md).
