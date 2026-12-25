# SPDX-License-Identifier: Apache-2.0
"""Scale independent groups of 64, keeping RoPE separate from the latent."""
import torch


def encode(x):
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.size(1)!=576:
        raise ValueError("expected GLM compressed KV")
    groups=x.float().view(-1,9,64)
    scale=groups.abs().amax(-1).clamp_min_(1e-12).div_(448)
    z=(groups/scale.unsqueeze(-1)).clamp_(-448,448).to(torch.float8_e4m3fn)
    return torch.cat((z.view(torch.uint8).flatten(1),scale.view(torch.uint8)),1)


def decode(b):
    if b.ndim!=2 or b.size(1)!=612 or b.dtype!=torch.uint8 or not b.is_contiguous():
        raise ValueError("invalid GLM FP8 packet")
    scale=b[:,576:].view(torch.float32).unsqueeze(-1)
    groups=b[:,:576].view(torch.float8_e4m3fn).view(-1,9,64)
    return (groups.float()*scale).bfloat16().flatten(1)
