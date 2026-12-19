# GLM-5.3 KDA transfer from TP4/PCP2 or TP2/PCP4 to TP1/DP8

The Mooncake connector negotiates a component-aware transfer path for GLM-5.3.
The hybrid-state guard remains active for unsupported layouts and topologies.

## Supported Boundary

The initial capability is deliberately limited to:

- `Glm5NextForConditionalGeneration`, 64 KDA heads, head dimension 128.
- P: TP2/PCP4 or TP4/PCP2, DP1/local1; D: TP1, PCP1, DP8/local8.
- PP1, DCP1, MTP3, replicated-PCP states; no DSA layer splitting or CP head sharding.
- Two packed states per KDA page: BF16 conv and FP32 recurrent state, conv width 6.
- Canonical contiguous page contents and the existing separately checked padded page stride.
- Matching SD or DS conv layouts on both sides.

Unknown layouts, additional state components, mismatched dtypes, unnegotiated
peers and other heterogeneous-TP topologies remain rejected. Same-TP transfers
use their original whole-page path. This does not claim general Mamba/GDN,
Mamba2, reverse TP1→TP2, or arbitrary-TP support.

## Mapping

The new metadata fields default to an absent capability for older peers:
`glm53_kda_tp2_to_tp1`, `glm53_kda_tp4_to_tp1` and `glm53_kda_layouts`
(versioned per-layer layouts). TP4 requires its own capability on both peers;
an older TP2-only peer cannot accidentally opt in to TP4 transfers.
Each pull keeps the TP width used to select its endpoints and count replies.
Later bootstrap responses for the same engine cannot change the handshake
or the verification layout of a pull already in progress. The decoder
checks the TP/PCP pairing and requires one distinct endpoint per shard. A TP1
pull advertises neither heterogeneous capability. The producer rejects ambiguous
or mismatched widths, so a partial bootstrap response cannot select fewer shards.
Both ends must run the same revision. The PP1 handshake also checks the complete
attention and state layer sets, dimensions and state-content byte counts.

A P state page contains conv followed by recurrent state. Each conv is itself
`q|k|v`: P0 `[q0,k0,v0]`, P1 `[q1,k1,v1]`, while D needs
`[q0,q1,k0,k1,v0,v1]`. The planner emits three channel spans per time row for
SD, or three channel/time spans for DS, plus a separate recurrent-head span.
Page padding never enters the TP offset calculation or transfer payload.
There is no new collective, precision conversion or full-state staging buffer.

For TP4 each producer has 16 of the 64 heads. The same component-wise mapping
writes each q/k/v quarter and each recurrent-head quarter to its own destination
range. A producer rank is bounded by its explicitly negotiated TP size, limited
to 2 or 4. The existing TP2 planner wrapper retains its TP2-only contract.

KDA regions are excluded from the generic replicated-MLA/head-slice length check
only after the state-layout handshake succeeds. All other cache regions retain
their existing spec/topology checks. KV group identity and null state slots
remain distinct from physical attention pages.

Different TP widths can also change automatic hybrid logical-page sizing. For
example, a producer page may cover 4480 tokens and a consumer page 8832 tokens.
The kernel size and each peer's page factor are
negotiated, not inferred from the other peer. Applying the
producer's factor to consumer IDs can write attention KV to the wrong addresses,
even if every conv/SSM digest matches. The handshake therefore carries the
consumer page factor, kernel size and per-request prefill token boundary.
The producer expands each peer's IDs independently and maps corresponding
token positions, including an unhashed consumer suffix after prefix hits.
Uncomputed final-page padding is not copied. Mismatched prefill boundaries,
kernel sizes or insufficient block tables fail before any request is released.

For GLM5Next sparse indexer pages, the TP2/TP4 to TP1 handshake also checks
the FP8 K-cache encoding selected when the K-pool kernels were installed.
The `normal` encoding requires gfx938 and enabled custom ops. Otherwise the
kernel uses `preshuffle`. Equal page sizes do not imply compatible encoding.
Both peers must report the same known encoding before any write. Indexed
pulls advertise the producer width in a separate field so older producers
cannot silently ignore the layout check. Upgrade both peers together.
Equal-TP transfers keep their existing protocol.

Existing replicated-PCP registration exports PCP rank 0 from every P TP rank.
The D fan-out waits for all two or four producers; the adapter does not mark a
request ready after a single shard or after a failed shard. Existing N−1 state
handoff, prefix-cache ownership and MTP state-window semantics are preserved.

Planning, submission and transfer failures release the batch's reservations so
expired requests can be reclaimed. If the sender coroutine is cancelled during
a synchronous transfer, its source pages stay reserved until the executor finishes.

The first P request to claim a transfer ID owns its source pages until release.
A conflicting registration or abort cannot change the page table or release
the owner's blocks. Each producer counts a consumer TP rank once per transfer.
Children in one batch share a source hold. Concurrent pulls from distinct
children can use disjoint destination pages while the source is still held.
P rejects retries that overlap an active write or target an already counted
rank. An early pull that times out or is cancelled leaves no placeholder after
the last waiter exits unless P claimed it. On timeout the sender drains
pending ready tasks before attempting to send the error response.

Route children sharing a transfer ID to the same D scheduler. It dispatches
the first batch together and uses local prefill for queued siblings and for
later arrivals within the receive timeout. This decision precedes external
block allocation. The scheduler remembers the producer engine and transfer ID
for `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 60` seconds after dispatch.
Independent D schedulers and new requests must use unique transfer IDs.

The consumer tracks outstanding request IDs separately on each producer
connection. Duplicate or unknown IDs and an incomplete `FINISH` trigger the
connector's KV load error path. One producer cannot acknowledge another
producer's shard.

## Validation

```bash
python3 -m pytest tests/runtime_patch/test_glm53_kda_heterotp.py \
  tests/runtime_patch/test_hcu_mooncake_contract.py \
  tests/runtime_patch/test_kv_transfer_state.py -q
```

The added tests cover real cache views and planner memmoves for SD/DS, padded
pages, wrapped hybrid specs, null blocks and a physical attention-block ratio of
17; byte-for-byte conv/SSM goldens; disjoint destination ranges; dtype, shape,
rank, payload and protocol failures; unsupported topology; and two-shard success
and failure completion. These CPU tests do not by themselves prove model accuracy.

The page-geometry regressions additionally exercise 35/69 kernel-page factors
at a 128-token test kernel size, token boundaries through 102400 tokens,
consumer prefix-hit suffixes and real planner memmoves. These fixture dimensions
are not a substitute for checking the selected vendor backend's live geometry.

For bounded live validation only, set
`VLLM_HCU_GLM53_KDA_TRANSFER_VERIFY_DIR` to a unique directory on each node
before cache registration. Each worker keeps that setting until it registers
its caches again.
P records SHA-256 hashes of actual source segments before sending; D records
corresponding destination segments after all producers acknowledge and before
decode is released. D reads each non-null state page once for all producer ranks.
Match request/layer/destination-slot/rank/offset/length keys.
This option adds device-to-host copies and synchronization: **disable it for performance runs**.

Live acceptance must include a successful real proxy route, component digests,
properly chat-templated outputs, an isolated D-local reference, long/concurrent
requests, prefix-cache behavior, MTP acceptance and D graph initialization.
Bare text completion from a chat checkpoint is not a reliable semantic oracle;
repetitive or truncated text is retained as a failed semantic diagnostic, not
silently reclassified as success because its HTTP stream completed.

## Deployment

Deploy the same plugin revision on both nodes. Use `MooncakeConnector` with
`kv_producer` on P and `kv_consumer` on D. Keep PCP state replication enabled.
The TP4/PCP2 to TP1/DP8 validation used `FLASHMLA_SPARSE`, `fp8_ds_mla`,
`deep_gemm`, `deepep_low_latency`, MTP3, prefix caching, eager prefill and
`FULL_AND_PIECEWISE` decode graphs. Accuracy validation does not measure
long-context throughput.
