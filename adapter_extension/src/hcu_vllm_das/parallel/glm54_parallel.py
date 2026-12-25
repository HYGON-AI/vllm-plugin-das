# SPDX-License-Identifier: Apache-2.0
"""Single scheduler, aligned groups. CP partitions queries, DP partitions requests."""
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .glm54_ops import experts, project


def gather(t, group):
    out = t.new_empty((8 * len(t), *t.shape[1:]))
    gather_rows = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    gather_rows(out, t.contiguous(), group=group)
    return out


def replicate(pair, axis, group):
    w, s = pair
    full = gather(w, group)
    if axis == 0:
        return full, gather(s, group)
    return torch.cat(full.chunk(8), 1), s


def fuse(a, b):
    return tuple(torch.cat(pair) for pair in zip(a, b))


def replicas(layers, group):
    """Run once after IPC import. Keep CT expert shards and IPC views immutable."""
    result = []
    for layer in layers:
        copy = layer.copy()
        for name in ("qb", "kb", "down", "out", "gate", "up"):
            copy[name] = replicate(layer[name], int(name in ("out", "down")), group)
        copy["qkv"] = fuse(copy.pop("qa"), copy.pop("ka"))
        copy["gate_up"] = fuse(copy.pop("gate"), copy.pop("up"))
        result.append(copy)
    return result


def mlp(h, layer, ep, rank, valid_rows, *, capture=None):
    """Dispatch BF16 rows to the disjoint EP shards, return only local rows."""
    if "packed" in layer:
        x = gather(h, ep)[:valid_rows]
        scores = F.linear(x.float(), layer["router"]).sigmoid()
        ids = (scores + layer["bias"]).topk(8, -1).indices
        if capture is not None:
            capture(ids)
        weights = scores.gather(1, ids)
        weights *= 2.5 / weights.sum(1, keepdim=True).clamp_min(1.e-20)
        partial = experts(x, ids, weights, layer["packed"], rank)
        padded = F.pad(partial, (0, 0, 0, 8 * len(h) - valid_rows))
        routed = torch.empty_like(h, dtype=torch.float32)
        scatter_rows = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)
        work = scatter_rows(routed, padded, group=ep, async_op=True)
    shared = project(project(h, layer["gate_up"]), layer["down"], swiglu=True)
    if "packed" not in layer:
        return shared
    work.wait()
    return (shared.float() + routed).bfloat16()


class Phase:
    """Each step has the same collective order even for inactive decode ranks."""

    def __init__(self, group, decode, size, rank):
        self.group, self.decode, self.size = group, decode, size
        if size < 1 or (decode and size > 8):
            raise ValueError("invalid GLM54 phase size")
        self.width = (size + 7) // 8
        self.begin = self.width * rank

    def shard(self, x):
        indices = torch.arange(self.width, device=x.device) + self.begin
        return x.index_select(0, indices.clamp_max(self.size - 1))

    def collect(self, x):
        return gather(x, self.group)[:self.size]


def attend(q, kv, pos, selected, window=None):
    """GLM uses 256-wide heads. Normalize DSA and second-cycle SWA together."""
    timeline = torch.arange(len(kv), device=q.device)
    if selected is not None and len(q) == 1:
        kv = kv.index_select(0, selected[0])
        mask = selected <= pos[:, None]
    else:
        mask = timeline[None, :] <= pos[:, None]
        if selected is not None:
            mask &= torch.zeros_like(mask).scatter_(1, selected, True)
    if window is not None:
        offsets = pos[:, None] - timeline[None, -len(window):]
        mask = torch.cat((mask, (offsets >= 0) & (offsets < 128)), -1)
        kv = torch.cat((kv, window))
    k, v = kv.unbind(1)
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1),
                                         v.transpose(0, 1), attn_mask=mask, scale=1 / 16)
    return out.transpose(0, 1).reshape(len(q), -1)
