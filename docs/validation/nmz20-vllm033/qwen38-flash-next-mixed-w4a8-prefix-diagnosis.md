# Qwen3.8 Mixed W4A8 prefix output follow-up

The target still shows warm versus cold output differences with MTP disabled.
The paired quality and strict IPC results remain scoped to the original MTP3
recipe. There was no new quality run or deployment policy change.

Both diagnostics ran 44 requests on physical cards 3 and 7 in strict target
IPC mode, with rank-pinned replays of the original prompts plus token IDs,
top-5 logprobs, and two salted cold controls.

| Result | MTP3 | MTP off |
| --- | ---: | ---: |
| API and Prometheus cache-hit agreement | 44/44 | 44/44 |
| Physical hybrid cache page | 3200 | 3136 |
| MTP draft tokens | 492 | 0 |
| Warm versus first cold differences | 4/8 | 3/8 |
| Cold versus cold differences | 3/8 | 1/8 |
| First-token-only warm versus cold differences | 0/2 | 0/2 |

The first changed generated token was at positions 4–6. For example, the
warm extension on rank 0 selected EOS at position 6 with and without MTP.
Its matched cold request selected the continuation in both modes. The
3200-hit cases are not aligned to the 3136-token physical page without MTP.
Unique salts prevented cache hits, but some zero-hit cold outputs still
differed. These observations do not establish a kernel, state or scheduling
root cause.

MTP3 completed the request matrix before shutdown. A transient out-of-container
KFD PID on card 3 appeared during shutdown and the supervisor reported 143.
The MTP-off engine and supervisor exited 0. Both runs finished with cards 3 and
7 at 3 MiB and no associated KFD PID.

MTP3 evidence: `task_dir/nmz30-vllm033-2gpu/qwen38-mixed-prefix-diagnosis.vIHPvQuy`. MTP-off comparison: `task_dir/nmz30-vllm033-2gpu/qwen38-mixed-prefix-no-mtp.nPiJjqzk`.
