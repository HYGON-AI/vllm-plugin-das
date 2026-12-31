# D76 LM-head plan regenerated on 127

This directory contains the D76 plan table measured on the 127 gfx938/BW1301_LC node with DTK 26.10 and PyTorch 2.13.0. The table covers all 102 shapes used by the D76 selector (`1..96, 102,108,114,120,126,128`). Each selected rocBLAS solution passed exact FP32 bit comparison against `torch.mm` in eager and graph-compatible probe checks.

Hardware fingerprint

- GPU `BW1301_LC`, gfx938:sramecc+:xnack-, 64 CU
- HIP `7.2.26365`, Torch `2.13.0`
- Static library digest `c4e61ea2e81da0d70f8f472062ca6da16b0fb7778c7580c8b3bfd5d75fde7a83`
- Table SHA `24968d0c07a27be83f3861f363f297df2466c0561118c66b7153611888d88c20`

Validation output

```
D76_READY sha=24968d0c07a27be83f3861f363f297df2466c0561118c66b7153611888d88c20 verified=102 rows=102 FP32_BITS_OK
```

The table must only be used on a matching runtime fingerprint. If DTK or rocBLAS libraries change, rerun `probe.py` and update `pin.py` instead of forcing the old plan.

## Rebuilding on a new DTK image

Run this inside the same image and with the same `PYTHONPATH` used by the
service. Use one otherwise idle HCU for the probe. The probe writes JSON
records to stdout, so keep the raw log as an audit artifact.

```bash
cd /path/to/d76_127
export HIP_VISIBLE_DEVICES=15
python3 probe.py roc all > roc_127.log
python3 probe.py lt all  > lt_127.log
python3 build_table.py --roc-log roc_127.log --lt-log lt_127.log --out table.json
python3 refresh_pin.py
```

`build_table.py` requires an exact, graph-compatible result for every one of
the 102 selector shapes. It chooses the fastest exact native candidate for
each shape and rejects incomplete logs or candidates slower than the torch
control. `refresh_pin.py` updates the table and code digests together. Keep
the two raw logs beside the bundle so a plan choice can be audited later.

If table assembly must happen outside the HCU image, pass `--offline` to
`build_table.py`. That mode only uses the probe metadata and writes a draft.
The draft must be copied into the target image and pass the normal service
preflight, which checks the live DTK libraries, GPU fingerprint, and exact
FP32 output before it can be installed.

After producing `table.json`, update `TABLE_SHA` and `CODE_SHA` in `pin.py`
with SHA-256 values from the files in this directory. Then run the service
preflight. A valid rebuild must print `D76_READY` with 102 rows and
`FP32_BITS_OK`. Do not edit only the `hardware.name` field. That would make
the fingerprint appear compatible while retaining measurements made against a
different library/device image.

The 127 bundle was regenerated with the exact runtime fingerprint
`BW1301_LC / gfx938:sramecc+:xnack- / 64 CU / HIP 7.2.26365 / Torch 2.13.0`.
