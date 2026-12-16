# Official Mooncake proxy source

Unmodified upstream source pinned to vLLM PR70300 merge commit
`5f1df80d3663a236c4b30d0948dca6f83619f227`, retrieved 2026-12-07.

[Source](https://github.com/vllm-project/vllm/blob/5f1df80d3663a236c4b30d0948dca6f83619f227/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py)

File SHA256: `ed6d75b20026fd8714748e6bd3803b1ddaf3857f76ab6f397dbce52582d2e16f`.
This freezes the request coordination implementation; it does not qualify HCU,
the installed Core033 connector ABI, or HY4 Flash DFly KV/first-decode behavior.
