# SPDX-License-Identifier: Apache-2.0
"""Build isolated subsets of the tested EP8 features. No device is used."""

import argparse
from pathlib import Path

import stage_ep8_admission as admission
import stage_ep8_chain as chain
import stage_ep8_draft as draft
import stage_ep8_events as timers
import stage_ep8_frontend as frontend
import stage_ep8_ids as ids
import stage_ep8_index as index
import stage_ep8_mask as mask
import stage_ep8_peer as peer
import stage_ep8_score as score
import stage_ep8_slots as slots
import stage_ep8_vote as vote
from ep8_variant import create
from stage_d8_peer import change

OPTIONS = (
    "chain",
    "score",
    "slots",
    "index",
    "mask",
    "draft",
    "vote",
    "ids",
    "api2",
    "api4",
    "api8",
    "fx",
    "events",
    "peer",
)


def backend_config(code):
    mark = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    code = change(
        code, mark, '    env.update(HY4_EP8_FX="1", VLLM_USE_AOT_COMPILE="0")\n' + mark
    )
    mark = '        "mode": 3,\n        "cudagraph_mode": "FULL_AND_PIECEWISE",'
    return change(
        code, mark, mark + '\n        "backend": "eager", "custom_ops": ["none"],'
    )


def compose(fns):
    transforms = tuple(fns)

    def patch(code):
        for transform in transforms:
            code = transform(code)
        return code

    return patch


def merge(operations):
    # Validate each input against the original file before applying *any*
    # transform. For shared modules one digest is allowed for all edits.
    changes, extras, cli = {}, {}, []
    for patches, files, edit in operations:
        for name, (digest, fn) in patches.items():
            expected, fns = changes.setdefault(name, (digest, []))
            if digest != expected or name in extras:
                raise ValueError(f"Ambiguous source for {name}")
            fns.append(fn)
        for name, data in files.items():
            if name in changes or name in extras:
                raise ValueError(f"Conflicting addition {name}")
            extras[name] = data
        cli.append(edit)
    return (
        {n: (h, compose(fns)) for n, (h, fns) in changes.items()},
        extras,
        compose(cli),
    )


def plan(base, features, core=None, widths=None, ceiling=None, rotary=None):
    requested = set(features)
    if (
        base not in timers.BASES
        or len(requested) != len(features)
        or (not requested and widths is None and ceiling is None and rotary is None)
        or requested.difference(OPTIONS)
    ):
        raise ValueError("Choose distinct features on a qualified EP8 base")
    if ("chain" in requested) != (core is not None):
        raise ValueError("Only the iHC chain requires an extra core directory")
    ops = []
    if ceiling is not None:
        ops.append(admission.additions(base, ceiling))
    counts = [int(name[3:]) for name in features if name.startswith("api")]
    if len(counts) > 1:
        raise ValueError("Select a single frontend configuration")
    if counts:
        ops.append(frontend.additions(counts[0]))
    if rotary is not None:
        if "fx" in requested:
            raise ValueError("Require Inductor rounding for native Q/K fusion")
        from stage_ep8_rotary import additions as rotary_additions

        ops.append(rotary_additions(rotary))
    if widths is not None:
        if "fx" in requested:
            raise ValueError("INT8 activation experiment requires Inductor")
        from stage_ep8_act import additions

        ops.append(additions(widths))
    if "chain" in requested:
        ops.append(
            (chain.PATCHES, chain.additions(core.resolve(strict=True)), chain.cli)
        )
    for name, package in (
        ("score", score),
        ("slots", slots),
        ("index", index),
        ("mask", mask),
        ("draft", draft),
        ("vote", vote),
        ("ids", ids),
    ):
        if name in requested:
            extras = {} if name == "mask" else package.extensions()
            ops.append((package.modifications(base), extras, package.cli))
    if "peer" in requested:
        ops.append(({}, {}, peer.cli))
    if "fx" in requested:
        ops.append(({}, {}, backend_config))
    if "events" in requested:
        filename = "ep8_stage_events.py"
        ops.append(
            (
                {"deepep1536_phase.py": (timers.BASES[base][1], timers.patch_phase)},
                {filename: Path(__file__).with_name(filename).read_text()},
                timers.patch_cli,
            )
        )
    return merge(ops)


def build(
    work, base, dest, features, core=None, widths=None, ceiling=None, rotary=None
):
    return create(
        work,
        base,
        dest,
        *plan(base, features, core, widths, ceiling, rotary),
        only_short="score" in features,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", choices=timers.BASES)
    p.add_argument("dest")
    p.add_argument("features", nargs="*", metavar="feature", help=", ".join(OPTIONS))
    p.add_argument("--admit", type=int, choices=(48, 128))
    p.add_argument("--core", type=Path)
    p.add_argument("--widths")
    p.add_argument("--rotary")
    a = p.parse_args()
    print(
        build(
            Path.cwd(), a.base, a.dest, a.features, a.core, a.widths, a.admit, a.rotary
        )
    )
