# SPDX-License-Identifier: Apache-2.0
"""Convert a validated offline HCU proposal to Core 0.36 initial_placement."""
import argparse
import json
from pathlib import Path

import numpy as np

from .static_eplb import load_static_eplb_plan


def export_plan(plan, destination, layer_ids, world_size):
    from vllm.distributed.eplb.initial_placement import InitialPlacement

    path = Path(destination)
    if path.suffix != ".npz" or plan.record_kind != "proposal":
        raise ValueError("Export requires a proposal and a .npz destination")
    if world_size < 1 or plan.num_physical_experts % world_size:
        raise ValueError("Physical slots must divide evenly across EP ranks")
    rows = plan.physical_to_logical_map.numpy()
    ids = list(layer_ids)
    if (len(ids) != len(rows) or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("Specify one distinct nonnegative layer ID per placement row")
    # Do not replace an active serving plan. Core caches loaded plans by path.
    with path.open("xb") as stream:
        np.savez(stream, phys2log=rows, layer_ids=np.asarray(ids), world_size=world_size)
    loaded = InitialPlacement(str(path))
    logical = plan.num_logical_experts
    if loaded.num_redundant_experts(logical, world_size) != plan.num_redundant_experts:
        raise ValueError("Core reported a different replica count")
    for i, row in zip(ids, rows):
        actual = loaded.row(i, logical, plan.num_physical_experts, world_size)
        if not np.array_equal(row, actual):
            raise ValueError(f"Core placement changed for layer {i}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proposal", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model-key", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--ep-size", required=True, type=int)
    layers = p.add_mutually_exclusive_group(required=True)
    layers.add_argument("--first-moe-layer", type=int)
    layers.add_argument("--layer-ids", type=int, nargs="+")
    args = p.parse_args()
    meta = json.loads(args.proposal.read_bytes())["model_maps"][args.model_key]
    n = meta["num_moe_layers"]
    plan = load_static_eplb_plan(
        args.proposal, model_key=args.model_key, expected_model_name=args.model_name,
        expected_shape=(n, meta["num_physical_experts"]),
        num_logical_experts=meta["num_logical_experts"],
        num_redundant_experts=meta["num_redundant_experts"], require_proposal=True,
    )
    ids = args.layer_ids or range(args.first_moe_layer, args.first_moe_layer + n)
    export_plan(plan, args.output, ids, args.ep_size)
    print(json.dumps({"initial_placement": str(args.output.resolve()), "rebalance": False}))


if __name__ == "__main__":
    main()
