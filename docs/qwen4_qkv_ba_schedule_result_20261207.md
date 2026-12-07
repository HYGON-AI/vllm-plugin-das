# QKV/BA scheduling experiment

Offline only, no production hook. Independent BA CTAs moved from quantization launch into QKV/conv launch.

288 full-chain graph replay cases passed bitexact output, convolution cache and SSM state checks across six actual parameter banks, two state precisions, two cache layouts, input strides, changed acceptance lengths and state slots. Separate quant/BA/QKV comparisons passed.

Full-chain median: 41.677020 -> 41.601455 us (0.1816%), seven alternating pairs. Too small to promote. Quant registers17/shared16; QKV+BA registers60/shared20480; no spills.

Artifacts: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qkv-ba-schedule-101503`. Not serving TPS.
