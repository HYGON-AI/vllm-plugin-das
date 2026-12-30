# SPDX-License-Identifier: Apache-2.0
"""Standalone HY4 Flash TP4 DFly5 synthetic control. Never a submission run."""

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path("hcu_vllm_das/models/hy_v4_flash")
PINS = {
    "quantization.py": "951b97ca91b9868871bdc9586f9de12ad1f784a228e9fcae31a100de713de040",
    "flash_ihc_backend.py": "c86a5c53464103a8ea3cce884d82a6a265bee091b40db4bb2f414fd589299d67",
    "dfly_config.py": "1ca6dbb1e879c726e90b29004602af24b0dd9e9bae3becf027612bdae7f75912",
    "candidate.py": "211cd4aa800fb3a1e83fe2cbcdc6e6d9d0247291fe536b9da639653d794e5b0c",
    "replay_big.py": "6edc8e3a0d5fdbb4eba0ad2428d0f526212d851dc9a0e071cedddceee89f1f81",
}


def render(name, data):
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(name)
    code = data.decode()
    if name == "dfly_config.py":
        code = code.replace(
            'family != "hy_v4" or parallel.prefill_context_parallel_size != 1',
            """not (family == "hy_v4_flash" and not tp_dp_graph and not ep_graph and n == 5
                    and parallel.prefill_context_parallel_size == 1
                    and parallel.tensor_parallel_size == 4 and parallel.data_parallel_size == 1 and not parallel.enable_expert_parallel
                    and self.synthetic_acceptance_length == 4.0 and self.synthetic_acceptance_rates is None)""",
        ).replace(
            "requires standard HY4 DP16 decode",
            "requires isolated HY4 Flash TP4 DFly5 length 4",
        )
    elif name == "candidate.py":
        code = code.replace(
            "    spec = {",
            """    if (tp, dp, args.ep, args.drafts, args.draft_sample) != (4,1,False,5,"greedy"):
        raise ValueError("Only TP4 DFly5 synthetic benchmark")
    spec = {""",
        ).replace(
            '"rejection_sample_method": "standard",',
            '"rejection_sample_method": "synthetic", "synthetic_acceptance_length": 4.0,',
        )
    elif name == "replay_big.py":
        code = (
            code.replace(
                'spec["rejection_sample_method"] == "standard"',
                """spec["rejection_sample_method"] == "synthetic"
        and spec["synthetic_acceptance_length"] == 4.0 and spec["num_speculative_tokens"] == 5
        and spec["draft_sample_method"] == "greedy" and (tp,dp)==(4,1)""",
            )
            .replace(
                "D sweep expects standard rejection sampling",
                "Expected synthetic DFly5 length 4",
            )
            .replace("Standard DFly rejection", "Synthetic DFly5 60%, diagnostic only")
            .replace(
                'row["dp_checked"] =',
                """row.update(submission_grade=False,synthetic=True,target_acceptance=0.60)
        row["dp_checked"] =""",
            )
            .replace(
                'summary = {"rc": rc',
                'summary = {"submission_grade": False, "synthetic": True, "rc": rc',
            )
        )
    else:
        code = code.replace(
            'rejection_sample_method == "standard"',
            'rejection_sample_method == "synthetic"',
        )
    if code == data.decode():
        raise ValueError("Missing edit in " + name)
    compile(code, name, "exec")
    return code


def stage(work):
    src = work / "tp_ropek530"
    dest = work / "tp_synth60"
    outputs = {}
    for name in PINS:
        local = name in ("candidate.py", "replay_big.py")
        source = work / name if local else src / ROOT / name
        output = work / ("s60_" + name) if local else dest / ROOT / name
        if source.resolve() != source.absolute() or output.exists():
            raise ValueError(source)
        outputs[output] = render(name, source.read_bytes())
    shutil.copytree(src, dest, symlinks=True)
    for path, code in outputs.items():
        path.write_text(code)


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve())
