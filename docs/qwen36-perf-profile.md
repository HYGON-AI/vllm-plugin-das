# Qwen3.6 single-card performance profile

This opt-in recipe targets Qwen3.6-35B-A3B-W4A8 on one gfx936, using the vLLM
0.28.1 HCU build. Choose it explicitly for this model and device. It does
not detect the model or hardware.

## Quick start

Install the plugin wheel in the matching environment. For a checkpoint you
trust, run the following command.

```bash
vllm-hcu-qwen36 "$MODEL_PATH" --trust-remote-code
```

The command enables `VLLM_HCU_QWEN36_PERF_OPT=1` before launching vLLM. It
binds to 127.0.0.1 on port 17110. Pass `--port` to change the port. It uses
four OpenMP threads and device 0 unless you set the thread count or device
visibility. Trusting remote code requires the explicit CLI option above.

The shortcut fixes the serving arguments from the 51802421 benchmark, including
a 40,960-token context, 65,536 batched tokens, 64 sequences, prefix caching,
aligned Mamba caching, and one video per prompt at 1 fps with up to 128 frames.
The 1,052 logical blocks assume 1,216 tokens per block, or 19,988 physical
64-token pages. The shortcut rejects a conflicting page size or a disabled
profile. Use the normal CLI for a different memory budget.

## Existing launch scripts

Set `VLLM_HCU_QWEN36_PERF_OPT=1` **before** starting the process and retain
your existing vLLM arguments. This expands the 30 environment defaults listed
in `vllm_hcu/qwen36_profile.py` during plugin import. They cover attention,
vision, GDN, MoE, quantization and scheduling. No serving arguments, device
selection or thread count are changed by the environment switch alone.

Explicit feature values win, including `0`. For example, the following
command keeps the recipe but disables native D256 paged attention.

```bash
VLLM_HCU_FLASH_ATTN_D256_NATIVE_PA=0 vllm-hcu-qwen36 "$MODEL_PATH" --trust-remote-code
```

For an unmodified baseline, start a fresh process using the normal vLLM CLI
without the master switch or any individual overrides. The switch is off by
default. Setting it to `0` does not clear existing environment variables.
