# HY4 Flash W4A8 D-only parallelism sweep

Experimental screening on 96 GiB gfx938 with Core 0.33, the HCU adapter, and DFly5.
Use an isolated source tree per variant. This does not change the production P path.
The 16-rank historical control uses synthetic acceptance (4.5 tokens per step).
It is a diagnostic reference only. Compare standard rejection sampling against
standard rejection sampling at matched client concurrency and context lengths.

## Source and server

Run inside the same DTK 26.10, Torch 2.13, Python 3.12 image as the baseline.
The HCU adapter must be installed. Supply absolute paths for the local model
(`MODEL`), public tokenizer (`TOKENIZER`), a new shared directory (`WORK`), and
a local copy of the plugin repository (`REPO`). Run from this script directory.

```bash
set -euo pipefail
REV=f53d3587b96a296a6bfa3694c003f28a65d22c8e
mkdir "$WORK"
git -C "$REPO" archive "$REV" adapter_extension/src | tar -x -C "$WORK"
SRC="$WORK/adapter_extension/src"
python3 -B -m unittest test_decode
python3 -B tp_apc.py "$SRC" "$WORK/tp_base"
python3 -B stage_moe.py "$WORK/tp_base" "$WORK/tp_src"
python3 -B stage_moe.py "$SRC" "$WORK/mixed_src"
python3 -B stage_ep8.py "$SRC" "$WORK/ep8_src"
common=(--model "$MODEL" --tokenizer "$TOKENIZER")
python3 -B candidate.py "${common[@]}" --run "$WORK/check" --src "$WORK/tp_src" \
  --tp 4 --dp 1 --devices 4,5,6,7 --port 31840 --budget 2048
python3 -Bu candidate.py "${common[@]}" --run "$WORK/tp4" --src "$WORK/tp_src" \
  --tp 4 --dp 1 --devices 4,5,6,7 --port 31840 --budget 2048 --start \
  >"$WORK/tp4.log" 2>&1
```

The first command validates the model configuration only. The second launches
the API. TP-only text APC is an opt-in trial on a hash-pinned copy of the plugin.
It needs on-device accuracy and graph validation before deployment. The source
commit above is from HYGON-AI/vllm-plugin-das, branch proj_033_hy4_flash_w4a8.
For TP2 DP2 pass `--src "$WORK/mixed_src"`. For EP8 pass `--src "$WORK/ep8_src"`.
Both directories must be generated from the original SRC independently.

| Candidate | Devices | Flags |
|---|---|---|
| TP2 DP2 | 0,1,2,3 | `--tp 2 --dp 2 --offload --budget 2048 --port 31810` |
| TP4 DP2 EP8 | 8,9,10,11,12,13,14,15 | `--tp 4 --dp 2 --ep --budget 384 --port 31870` |

Use different run, source copy, log, devices and port ranges for concurrent trials.
EP spans TP × DP. The EP transfer capacity limits the scheduled token budget.
Offload means frozen Engram host storage, not expert weight offload. Each trial
records source hashes, command, cache paths and device selection in trial.json.
Use a fresh directory and `--profile` for a separate torch profiler run.

## Scope of the trial copies

* The HCU adapter and Core must agree on CPU storage for frozen Engram tables.
  Only TP2 DP2 uses shared host tables in this sweep. For EP8 the local LL
  buffer is 1024 MiB alongside a separately computed RDMA buffer.
* The AITER package on this host lacks the exact N=384 configuration needed by
  the 4-card non-EP trials. stage_moe.py installs a process-local lookup for
  gfx938/64CU, E512, N384, K1536, top-k 16, BF16 activations with W4A8 only.
  It checks the AITER module and table hashes and leaves other lookups unchanged.
  The CSV records the shortest observed time among four candidate pairs at each
  sampled M. The candidates ran on different devices. Treat small differences
  as noise until repeated in isolation. Run verify_moe.py on a free card to check
  the combined table against the repository's torch_reference before reuse.
* The source EP owner admits gfx936 only. stage_ep8.py creates a separate
  gfx938/64CU owner for TP4 DP2, eight local EP ranks, 64 experts per rank,
  one RDMA domain and LL capacity 384. It retains weight and shape checks.
  Porting a device guard alone provides no evidence of numerical correctness.

## Measurement

Use the pinned customer pdbench and its vLLM 0.24.0 CPU client in a separate
environment. Supply the matching profile's audited YAML manifest, kit and dataset
directory. The template must describe the actual model, platform and image.
After server readiness, run the following on the same host with the same paths.

```bash
python3 -Bu replay.py --trial "$WORK/tp4/trial.json" --log "$WORK/tp4.log" \
  --kit "$KIT" --datasets "$DATASETS" --manifest "$MANIFEST" --revision "$REV + tp_apc.py" \
  --out "$WORK/tp4-256k" --bucket 256k --tiers 1 4 8 16 20
```

Repeat with the independent 1m template, datasets and output directory.
Only pass `--exclusive` and `--cold` if exclusivity and fresh compile caches
have actually been verified. Screening with concurrent services can fail the
kit's attestation check. Retain all checks and repeat finalists in isolation.
The script warms the replay set, re-touches prompts, checks full-length decode
stability, runs the unchanged kit twice per tier, and saves per-DP counter deltas.
Record mean TTFT, mean and P99 TPOT in ms, prefix hit rate, accepted draft fraction,
preemptions and output TPM divided by all physical devices. The two D targets
are 110,000 and 45,000 output TPM/card at mean TPOT ≤ 6.67 ms. These local KV
replays do not measure full PD transfer or accuracy. The client's standard tiers
cap at 20 concurrent requests across the entire service.
