# DeepSeek‑V4.1 LayerSplit Mooncake L3

Start an external Mooncake Master and an RDMA Store with host-memory capacity. On the Prefill service, use `--enable-layer-split`, `--enable-prefix-caching` and `--swa-bounded-replay`. Configure the existing P/D connector with these fields in `--kv-transfer-config`:

```json
{
  "kv_connector": "HcuLayerSplitMooncakeConnector",
  "kv_connector_module_path": "hcu_vllm_das.mooncake_layer_split",
  "kv_role": "kv_producer",
  "kv_load_failure_policy": "recompute",
  "kv_connector_extra_config": {
    "mooncake_protocol": "rdma",
    "device_name": "mlx5_1",
    "hcu_dspark_context": true,
    "hcu_l3_store": {
      "config_path": "/path/to/mooncake-store.json",
      "namespace": "dsv41-w4a8-checkpoint-and-layout-revision"
    }
  }
}
```

Set `hcu_dspark_context` to `true` for the dSpark P/D configuration. The Store JSON is the vLLM `standalone-store` configuration. For example:

```json
{
  "mode": "standalone-store",
  "master_server_address": "192.0.2.10:50156",
  "metadata_server": "http://192.0.2.10:8095/metadata",
  "protocol": "rdma",
  "device_name": "mlx5_1",
  "global_segment_size": 0,
  "local_buffer_size": 8388608
}
```

Use the same namespace for Prefill instances with identical weights, PCP width, and runtime KV formats. Change it when any of those changes. For example, use a separate namespace such as `dsv41-w4a8-int8-heads-pcp4-v1` for the W4A8 INT8-head checkpoint with `--prefill-context-parallel-size 4`. The Prefill producer uses `recompute` when L3 is enabled so a missing L3 page can be recomputed. For P/D serving, set `hcu_l3_store` on the Prefill producer and use the existing owner-aware consumer on Decode.

The Store holds complete, hash-addressed compressed KV and Indexer pages. On HCU, the model uses paged SWA. The Store also keeps the live target and dSpark SWA window pages required at the hit boundary. A hit requires every participating owner shard and the complete window. The Prefill scheduler waits for all restores. If data disappears between lookup and restore, the request falls back to recompute. Store writes hold their GPU pages until both the write and any P/D handoff complete.

Replay-dependent SWA and dSpark pages are keyed by the snapshot's end and by the replay mode selected on the worker. A fresh forward must produce the complete window before the worker can publish it. Lookup probes a representative page first, then checks all window pages for that same mode before loading. With a CR2 compressor ring, an identical prompt resumes from an earlier aligned hit when one exists, or recomputes. Starting at the final token would require an open pair in the ring, which L3 does not persist.
