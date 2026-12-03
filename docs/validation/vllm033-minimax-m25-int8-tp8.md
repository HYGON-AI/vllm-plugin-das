# MiniMax M2.5 Channel INT8: v0.33 TP8 service and HumanEval

This records successful reuse of existing interfaces, not a new INT8 kernel.
No Adapter/Plugin production source changes were required. Core's public INT8
registry admits the existing Plugin HcuAiterInt8Experts. Stock official4ba787ec
without that interface rejected the same explicit AITER backend.

## Tested combination

Source-linked Core6d95a597b81ebbdb8e5ac4eb561f7b9baf09ff51 (HCU v0.33 branch,
not pristine official4ba787ec), Adapter603274d24ade8f274e01ba18a3df083db01c660b,
Plugin aeafc6bd56c5bc6631800851370b3283fdbf8031, with installed native libraries.
DTK2610/Python3.12; full distribution versions and raw evidence hashes are in
[evidence.json](minimax-m25-channel-int8-tp8/evidence.json).

Hardware: eight gfx938/BW1100 devices. TP8, no EP/MTP option, prefix caching enabled.
Checkpoint: CT symmetric per-channel INT8 weights/dynamic per-token INT8 activations,
256experts, hidden3072, intermediate1536 (192 per TP shard), top8.

## Recorded launch command

```bash
export VLLM_PLUGINS=hcu_adapter
# Optional deployment assertion: fail early if the existing provider cannot register.
export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hcu-aiter-int8-moe
/usr/local/bin/python -m vllm.entrypoints.cli.main serve /llm-models-2/hygon/MiniMax-M2.5-Channel-INT8-w8a8 --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 --served-model-name default_model --trust-remote-code --attention-backend FLASH_ATTN --moe-backend aiter --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser minimax_m2 --reasoning-parser minimax_m2 --max-model-len 65536 --max-num-batched-tokens 16384 --max-num-seqs 64
```

Replace the absolute checkpoint path for your deployment. The assertion does not
enable a missing API. The HCU Core public INT8 backend registry is a prerequisite.

## Accuracy command and result

```bash
evalscope eval --model default_model --api-url http://127.0.0.1:8202/v1 --api-key EMPTY --eval-type openai_api --generation-config '{"timeout":6000,"max_tokens":30000,"temperature":0,"top_p":1,"extra_body":{"chat_template_kwargs":{"reasoning_effort":"low"}}}' --eval-batch-size 8 --timeout 6000 --limit 164 --work-dir ./eval-output --datasets humaneval --seed 42
```

| Item | Observed result |
| --- | --- |
| Service | SERVER_READY; evaluation HTTP200 responses |
| HumanEval |156/164; report accuracy/pass@1=0.9512 |
| Evaluation | Exit0; EvalScope1.15.1 |
| Default Graph | Capture completed in service log |
| Provider route | AITER selected; config-miss whole-call Triton fallbacks observed |
| Shutdown | Worker grace timeout/SIGTERM and nanobind leak diagnostics remain |

The generation config sent reasoning_effort=low; this does not establish that the
model template implements that option. Full requests/reviews are retained locally.
No response normalization or new scorer was introduced by this documentation change.

## Scope and limitations

Run20261203_183901 / evaluation20261203_184307, manually executed by the user.
AITER registration is not proof of native ASM execution for every shape.
See the enumerated config-miss fallback shapes in evidence.json.
No new runtime optimization, performance gain,028 equivalence, positive prefix
reuse, long-context/tool correctness or clean-lifecycle claim is made.
The enabled prefix flag is not a positive cache reuse test.
Source-linked execution does not qualify freshly installed final wheels or an
arbitrary native ABI. The raw records precede this documentation-only commit.

AI assistance was used to prepare the validation record; the full-model run was
performed manually by the user. No Adapter PR is needed because its source is unchanged.
