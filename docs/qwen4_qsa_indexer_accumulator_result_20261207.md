# QSA indexer continuing FP32 accumulator, 2026-12-07

Only change versus the qualified horizontal input-quant/indexer candidate was `acc += tl.dot(x,w)` to `acc = tl.dot(x,w,acc)`, at unchanged BN32/stage1. No broad tile retuning.

Fifteen intermediate checks stopped each M profile at its first strict BF16 indexer mismatch: M1/layer7/std3 maxabs0.0078125; M3/layer3/std1e-20 maxabs1.6543612251060553e-24; M4/layer3/std.01 maxabs6.103515625e-5. Input quantization, scales and QKV remained exact in these cases. This fails the candidate's strict equivalence contract; it is not a whole-model accuracy measurement or proof that each difference harms quality. The gate was not loosened.

Closed before timing, serving hook, HumanEval or model restart. Successful request counters unchanged. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-indexer-accumulator-053431. Only plugin source edited; no vLLM changes, commit or push.
