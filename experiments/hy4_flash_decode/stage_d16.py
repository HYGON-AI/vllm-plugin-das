# SPDX-License-Identifier: Apache-2.0
"""Recreate the DP16 standard-verification graph service from the pinned role bundle."""

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "hy4_flash_trace_20261216/pdbench127"
PINS = {
    "d.py": "cd5082b284551ac8eea538a9e8826c325a1cf0283f528d0edc0fc11a0999e04d",
    "graph_policy.py": "dfe00464448f3e97b3d88e16a1d4c63df6d189a85565dc9bf20f64768944a7eb",
    "bin/vllm": "1763c6e32486fda31ed8d8e4311ed5b0e54745ba6c7479dd1026a98354a8e97c",
    "cold.py": "8955556889e063644abd421dfdd4cb20de75b168bfd01e7c7da9bbf69c319ff6",
    "serve_role.py": "98544bd7509849c133cb23fe0f27f31eea04437bd910cb25f73723f3df1dc85c",
}
CHANGES = {
    "d.py": [
        "        ref[ref.index(name)+1]=os.environ.get('HY4_D_BUDGET','128')\n    return baseline\n",
        "        ref[ref.index(name)+1]=os.environ.get('HY4_D_BUDGET','128')\n    from graph_policy import graph_argv, install\n    install()\n    ref[:]=graph_argv(ref)\n    baseline.REFERENCE['roles']['d']['verification']='standard'\n    if 'synthetic_acceptance_rate_target' in baseline.REFERENCE['roles']['d']:\n        baseline.REFERENCE['roles']['d']['synthetic_acceptance_rate_target']=None\n    return baseline\n",
    ],
    "graph_policy.py": [
        "        cmd.remove('--eager-dfly-draft')\n        return cmd\n",
        "        cmd.remove('--eager-dfly-draft')\n        v=cmd.index('--verification')+1\n        if cmd[v]!='synthetic': raise ValueError(cmd[v])\n        cmd[v]='standard'\n        j=cmd.index('--synthetic-acceptance-rate')\n        if float(cmd[j+1])!=0.7:raise ValueError('unexpected target')\n        del cmd[j:j+2]\n        return cmd\n",
    ],
    "bin/vllm": [
        "        if len(client.core_engines) == 16 and client.client_count == 1:\n            client.get_core_engine_for_request = LocalRoute(client)\n            print('HY4 local full-prompt affinity enabled DP16',flush=True)\n    cls.__init__ = patched_init\n",
        "        if len(client.core_engines) == 16 and client.client_count == 1:\n            client.get_core_engine_for_request = LocalRoute(client, stripe_new=True)\n            print('HY4 local full-prompt affinity enabled DP16 stripe-new=True',flush=True)\n    cls.__init__ = patched_init\n",
    ],
}


def stage(dest, probabilistic=False):
    if dest.exists():
        raise FileExistsError(dest)
    files = {"bin/local_route.py": (HERE / "local_route.py").read_text()}
    for name, digest in PINS.items():
        file = (BASE if name == "graph_policy.py" else BASE / "stage") / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Review updated role bundle {name}")
        s = file.read_text()
        if name in CHANGES:
            before, after = CHANGES[name]
            if s.count(before) != 1:
                raise ValueError(name)
            s = s.replace(before, after)
        if name == "graph_policy.py":
            eager = "            config['enforce_eager']=False"
            if s.count(eager) != 1:
                raise ValueError(name)
            s = s.replace(
                eager,
                eager
                + "\n            del config['synthetic_acceptance_length']\n            config['rejection_sample_method']='standard'",
            )
        if probabilistic and name in ("graph_policy.py", "serve_role.py"):
            if name == "graph_policy.py":
                marker = "            config['rejection_sample_method']='standard'"
                line = "            config['draft_sample_method']='probabilistic'"
            else:
                marker = "            args['speculative_config'].pop('synthetic_acceptance_length', None)"
                line = "            args['speculative_config']['draft_sample_method']='probabilistic'"
            if s.count(marker) != 1:
                raise ValueError(name)
            s = s.replace(marker, marker + "\n" + line)
        compile(s, name, "exec")
        files[name] = s
    dest.mkdir(parents=True)
    (dest / "bin").mkdir()
    for name, source in files.items():
        p = dest / name
        p.write_text(source)
        if name == "bin/vllm":
            p.chmod(0o755)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--probabilistic", action="store_true")
    args = parser.parse_args()
    stage(args.dest, args.probabilistic)
