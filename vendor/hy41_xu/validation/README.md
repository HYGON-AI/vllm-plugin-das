# HY4.1 validation adjustment

The v149 runtime dispatches matching FP8 shapes through D113 and D130 before the older D78 selector. The older harness required 32 `D78_HIT graph=1` lines and therefore exited with code 78 even when D113/D130 graph-capture markers were present.

`measure_v149.sh` keeps the D78 requirement when it is used, and accepts D113/D130 replacement coverage when the newer dispatch order has no D78 hits. This does not disable D78 or change kernel selection. It only prevents a stale validation assertion from discarding a healthy service.
