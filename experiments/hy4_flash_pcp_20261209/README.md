# Experimental Flash PCP backport

Reference: vLLM PR71040, fixed head
`c7525c62d62875c47b7b3262e78f54d1ec5f278e`.

`core033_pcp_global_write.patch` backports the five shared Core files onto the
installed 0.33.0 interfaces. Its exact input hashes are recorded in
`hy4_maas_opt_20261207/community_pcp71040_audit_20261209_v1/installed_core_api_inventory.json`.
The reference snapshot remains unchanged. The patch passes `git apply --check`
on that snapshot. It is mounted in the private component-test container
`hy4_flash_pcp_node17_chenhw5_20261209_v1`; resident P/D services use their
existing Core files.

The Flash changes split global IndexPool writes from local query metadata and
restore gathered key/position rows to causal order. PCP admission requires both
`HCU_HY4_FLASH_EXPERIMENTAL_PCP=1` and `additional_config.hy4_flash_pcp=true`.
It permits TP4*PCP2, TP2*PCP4 or TP1*PCP8 with DP/PP/DCP=1, text W4A8,
APC, AITER and native norms. It rejects HiSparse, EP and P-side DFly.
The PCP-aware Mooncake producer is permitted with the separate experimental PD
opt-in and explicit `kv_connector_module_path=hcu_vllm_das.hy4_pcp_mooncake`.
Core033's unwrapped connector has no PCP coordinate and is rejected before
weight loading. The wrapper reuses native transport: one PCP rank per TP
coordinate registers a sender, only TP0/PCP0 starts the bootstrap, and Core's
world-size completion aggregator retains KV until all real senders ACK.
It relies on the backport's complete replicated KV, not sharded PCP caches.
The HCU platform selects PIECEWISE Graph for PCP; D-side Graph and
DFly are configured independently. Admission is not model qualification.

Current validation:

- Fifteen CPU tensor/layout checks pass, including changing batch sizes and
  stable global-write buffer addresses. These do not execute a collective.
- `tests/vllm033/test_hyv4_flash_indexpool_pcp_hcu.py`: all four HIP chunk/tail
  and Graph replay cases pass on node17. The test loads frozen component files
  into an isolated process; installed packages and the resident model remain
  unchanged.
- Real eight-rank TP4*PCP2, TP2*PCP4 and TP1*PCP8 collective/pool/tail checks
  pass, 128 rank cases per topology, using both manual causal mapping and the
  backported Core DualChunkSwap layout. They include Graph replay, changing
  input, padding, zero-query ranks and three-axis positions.
- Real EngineArgs construction and model/quantization admission pass for all
  three native-PD producer configurations. Effective Graph mode is PIECEWISE.
  This step loads no model weights and captures no model Graph.
- With PCP disabled and the original image Core, the existing text DFly5
  configuration with APC disabled passes actual EngineArgs/model/quantization
  admission. Two preceding configurations were rejected by existing Graph
  admission and were retained as failures. No admission was widened for them.
- The focused CPU regression has 76 passing tests and 19 passing subtests.

The shared planner's IndexPool digest is updated for this plugin source.
Its reviewed Core utils backport digest is accepted only for the explicit PCP
experiment without the HiSparse environment opt-in. Digests use Python 3.12
AST serialization; other Core source changes remain rejected.
PCP8 still needs the shared Engram ownership path to avoid eight host copies.
Full compressed indexer/attention/MoE integration, model generation, HumanEval,
native PD transfer and performance remain unverified.

The current EP Graph/DFly candidate and the stable delivery branch are separate
from this worktree. No PCP performance result or deployment qualification has
been established by this preparatory backport.
