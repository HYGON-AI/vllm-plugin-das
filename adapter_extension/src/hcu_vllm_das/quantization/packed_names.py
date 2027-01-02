# SPDX-License-Identifier: Apache-2.0
"""Translate checkpoint packed suffixes into the layer-local names used by Core."""


def packed_shards(mapping, path):
    # CT target matching accepts multi-component suffixes. The ignore
    # matcher takes leaf keys, so strip the matched parent exactly once.
    for key, parts in mapping.items():
        if path == key or path.endswith("." + key):
            parent = key.rpartition(".")[0]
            return [part.removeprefix(parent + ".") if parent else part for part in parts]
    return []


def expert_pair(mapping, prefix, gate, up):
    fused = {("gate_proj", "up_proj"): "gate_up_proj", ("w1", "w3"): "w13"}.get((gate, up))
    shards = packed_shards(mapping, f"{prefix}.{fused}") if fused else []
    return fused, shards
