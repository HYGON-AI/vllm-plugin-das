# Qwen4 GDN HIP prefill convolution

Set `VLLM_HCU_GDN_CONV1D_PREFILL=1` before worker startup to opt in. The
default is off. Either `VLLM_HCU_USE_CUSTOM_OPS=0` or
`VLLM_HCU_QWEN4_AITER_OPS=0` disables it. Install AITER with
`aiter.ops.fla.gdn_conv1d_prefill_mixed` and warm the kernel before graph capture.

Only gfx936 BF16 prefill with 8192 channels, four taps, SiLU, 512–10240
tokens and one to eight requests of at least three tokens is eligible. The
builder uses CPU offsets once per batch. Mixed batches, speculative decode,
missing lengths, unsupported strides and older AITER builds keep the original
convolution. State may have either DS or SD layout and a padded history.
Each active sequence owns one positive live slot. Checkpoint export follows
the state update. A launch failure propagates without retrying that update.

Run `VLLM033_HCU_TEST=1 python -m pytest tests/vllm033/test_gdn_conv1d_prefill.py`
on gfx936 with the adapter extension on the Python path.
