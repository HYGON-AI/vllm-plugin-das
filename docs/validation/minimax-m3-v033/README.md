Support MiniMax-M3 on HCU vLLM 0.33 using Core model and scheduling implementations.

Validation: service ready and EvalScope HumanEval 163/164 (99.39%, pass@1 0.9939), run 20261204_151702. This is text accuracy, not a multimodal or performance qualification.

Startup command:
```bash
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=0
/usr/local/bin/python -m vllm.entrypoints.cli.main serve /llm-models-2/MiniMax/MiniMax-M3 --tensor-parallel-size 8 --host 127.0.0.1 --port 8202 --served-model-name default_model --trust-remote-code --enable-expert-parallel --distributed-executor-backend mp --attention-backend FLASH_ATTN --moe-backend triton --all2all-backend allgather_reducescatter --kv-cache-dtype bfloat16 --block-size 128 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser minimax_m3 --reasoning-parser minimax_m3 --no-async-scheduling --max-model-len 32768 --max-num-batched-tokens 16384 --max-num-seqs 64 
```

Source bases: Core 6d95a597b81ebbdb8e5ac4eb561f7b9baf09ff51, Adapter da534637acd7f1e6b6e712ea83e14a9b8e1c1617, Plugin 254fa1ad48ad4ca7b4a43334a11ebff3fa112c86. Runtime used source overlays with installed native libraries. The retained report is historical run evidence; source bytes were not fingerprinted by that run.
