# Experimental Flash PD on Core033

This isolated candidate follows the shared-KV design from upstream
[vLLM PR #70300](https://github.com/vllm-project/vllm/pull/70300), merged as
`5f1df80d3663a236c4b30d0948dca6f83619f227`. It is not deployed or GPU qualified.

The installed Core033 image does not contain upstream's modern DFly modules.
The plugin therefore keeps its existing DFly implementation and KV aliases.
This patch routes Flash TP4 PD around the standard HY4 VL PCP16/DP16 policy,
which deliberately rejects Flash targets. Private draft construction clears
its connector; the target runner retains ownership. Flash producers retain
the ordinary DFly path rather than entering the standard PCP producer's
zero-draft scheduler contract. Existing storage/group validation stays active.

The experimental lane uses the native Mooncake connector with producer or
consumer role, TP4 on each side, no EP, DP/PP/PCP/DCP=1, fp8_ds_mla and AITER.
Graph execution remains the V2 single-image prefix-cache configuration with
native RMSNorm. Explicit opt-ins are HCU_HY4_FLASH_EXPERIMENTAL_PD=1 and,
with DFly5, HCU_HY4_FLASH_EXPERIMENTAL_PD_DFLY=1. Both are off by default.
The prefill and decode servers must have the same speculative configuration.
Upstream's Nixl and DecodeBench allowlist does not certify HCU transport;
neither is opened by this candidate. Upstream PP is NVIDIA CUDA only, and
this patch keeps HCU PP disabled.

CPU policy checks cover inactive defaults, both roles, invalid transports,
parallelism, graph settings, immutable target ownership and DFly options.
Syntax checks cannot establish model startup or KV correctness. Before any
performance claim, verify both target/draft KV storage aliases after transfer,
first decode hidden state/index reconstruction, cache group ordering, partial
block and sliding-window boundaries, prefix hits, request preemption/abort,
changed-input graph replays, eight long-document checks and HumanEval >=58/64.
Then compare unprofiled 4P4D against the accepted TP4 and two TP4 instances
with a matched workload and both TTFT/TPOT tails. Existing historical PD
accuracy does not qualify this changed source tree.

Keep node18 under its existing conversation/controller until ownership is
explicitly handed over. This candidate neither starts a service nor changes
the accepted branch, installed wheel or active source bindings.
