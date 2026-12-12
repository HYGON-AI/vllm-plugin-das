# DeepEP auto Channel-FP8 transport and capture lifecycle

This feature supplies optional HT/LL execution for the paired gfx938
DeepSeek-V4 Channel-FP8 port; the model-specific extension activates it in a
separate dependent feature. It does not enable a transport for arbitrary models.

Adapter owns its platform registration bridge. Plugin publishes `deepep_auto`
in the audited v0.33 Pydantic schema and supplies its own communicator instead
of adding Core APIs or relabeling the user's backend. Existing backend choices
remain present. Unknown schema ownership or an official implementation of the
same backend requires re-evaluation rather than blind replacement.

Use real forward/capture descriptors: eager/piecewise prefill uses HT, and the
qualified decode-only FULL lifecycle uses LL. V2 warmup/capture uses a private
runner/manager factory with ContextVar state; Core ForwardContext, manager
classes and cross-rank padding/synchronization remain unchanged. A small batch
or an internal runtime mode of NONE is not sufficient evidence of decode.

Validate every RDMA capacity, not only the final hint. Shared HT traffic can
dirty the LL buffer, so clean once per forward/buffer using exact capacity,
hidden, expert count and top-k. Require the audited top-k-aware native cleanup
ABI. Cleanup must be captured for Graph replay rather than tracked only in
Python state. HT and LL quantization both use the audited non-swizzled token
scale layout and preserve packed scale storage identity and clamp10.

Legacy sources include Plugin `1228d9e6c37ab883d8c2e30f072c9bc9cdcabe0e`,
`2434b9b64c6dddeb654122e3c0882a5a0147922f` and
`2f876dd5d5961cd240b4f4f8d6f0eb045967429b` (#405). Adapt to the target
interfaces rather than copying legacy global patches.

Regression entry: `tests/vllm033/test_deepep_auto.py`. CPU doubles verify
capacity, capture, cleanup and quantization contracts, not native communication
accuracy. The full paired model's service, original command, complete HumanEval
and remaining baseline limitations must be recorded separately.

The submission-time intermediate trees pass 37 combined CPU tests from this
suite and the paired Adapter registry suite with GPUs hidden. Model activation,
scale aliases and C4 files are absent from those intermediate trees, so this
also verifies the proposed feature-commit dependency boundary.

This delivery is tied to Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`,
Adapter base `d83d04a7acae9f640575aa5546894620dc2366f8` and Plugin base
`9ff7c4f6b2140e0c97cec7c578aec6b849afd9c8`. Requalify native/source drift;
do not broaden support or infer whole-model performance gains from CPU tests.

Rollback the dependent model extension before this feature and restart; never
replace a live manager or switch a loaded layer's physical packed layout.
