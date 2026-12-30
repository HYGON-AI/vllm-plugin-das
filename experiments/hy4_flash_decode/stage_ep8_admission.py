# SPDX-License-Identifier: Apache-2.0
"""Extend mixed-batch target graphs independently of the DFly draft window."""

from stage_d8_peer import change
from stage_ep8_events import BASES

WIDE = [1, 2, 4, *range(6, 97, 6), 128]
BASE = [1, 2, 4, *range(6, 49, 6)]


def configure(code, ceiling):
    if ceiling not in (48, 128):
        raise ValueError("Invalid graph control")
    anchor = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    code = change(code, anchor, f'    env["HY4_EP8_ADMISSION"]="{ceiling}"\n' + anchor)
    if ceiling == 128:
        anchor = (
            "{1, 2, min(4, width)} | set(range(width, width * args.seqs + 1, width))"
        )
        code = change(code, anchor, anchor + " | set(range(54,97,6)) | {128}")
    return code


def phase(code):
    key = "    @wraps(native_prepare)"
    code = change(
        code,
        key,
        """    admission = int(os.environ["HY4_EP8_ADMISSION"])
    if (not graph or config is None or admission not in (48,128)
        or config.compilation_config.max_cudagraph_capture_size != admission
        or config.scheduler_config.max_num_seqs != 8
        or config.scheduler_config.max_num_batched_tokens != 128):
        raise RuntimeError("Unexpected target graph admission settings")
    arrival_rank = config.parallel_config.data_parallel_rank
    print(f'EP8_ADMISSION_BOUND {arrival_rank} {admission}',flush=True)
    # No device reads or per-step logging. Count host-side dispatch decisions
    # after cross-rank sync. Never change descriptors, batch masks or streams.
    admission_steps = 0
    large_batches = 0
    admission_hist = {}
"""
        + key,
    )
    key = "        batch = native_prepare(*args, **kwargs)"
    return change(
        code,
        key,
        """        nonlocal admission_steps, large_batches
"""
        + key
        + """
        admission_steps += 1
        real = batch.num_tokens
        padded = batch.num_tokens_after_padding
        if real > 48 or padded > 48:
            selection = args[2] if len(args)>2 else kwargs["batch_desc"]
            decision = selection.cg_mode.name
            category = "local" if real>48 else "remote"
            key = (category, decision, padded if decision!="NONE" else 0)
            admission_hist[key] = admission_hist.get(key,0)+1
            large_batches += 1
            if large_batches in (1,2) or large_batches % 128 == 0:
                stats = ",".join(f"{a}-{b}-{c}={n}" for (a,b,c),n in sorted(admission_hist.items()))
                print(f'EP8_ADMISSION_HIT {arrival_rank} {admission} {admission_steps} {large_batches} {real} {padded} {stats}',flush=True)
""",
    )


def additions(base, ceiling):
    if ceiling not in (48, 128):
        raise ValueError("Unknown mixed graph ceiling")
    return (
        {"deepep1536_phase.py": (BASES[base][1], phase)},
        {},
        lambda src: configure(src, ceiling),
    )
