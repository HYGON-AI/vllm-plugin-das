# SPDX-License-Identifier: Apache-2.0
"""Fixed-input HIP graphs for the seven-proposal network."""

import torch
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from .model import GDN_LAYERS, QSA_LAYERS


class DraftInputs:
    """Keep mutable runner state out of graph storage, including profiling KV."""

    def __init__(self, size, device):
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(size, *shape, device=device, dtype=dtype)

        self.tokens = zeros(dtype=torch.long)
        self.positions = zeros(dtype=torch.long)
        self.last = zeros(2048)
        self.aux = zeros(5, 2048)
        self.qsa = {
            i: (zeros(2048, 2, 512), zeros(2048, dtype=torch.bool)) for i in QSA_LAYERS
        }
        self.gdn = {
            i: (zeros(32, 128, 128, dtype=torch.float32), zeros(3, 2048))
            for i in GDN_LAYERS
        }

    def forward(self, model, n):
        def rows(pair):
            return pair[0][:n], pair[1][:n]

        return model(
            self.tokens[:n],
            self.positions[:n],
            last=self.last[:n],
            aux=self.aux[:n],
            qsa_memory=lambda i: rows(self.qsa[i]),
            gdn_memory={i: rows(pair) for i, pair in self.gdn.items()},
        )

    def stage(self, tokens, positions, *, last, aux, qsa_memory, gdn_memory):
        n = len(tokens)
        self.tokens[:n].copy_(tokens)
        self.positions[:n].copy_(positions)
        self.last[:n].copy_(last)
        self.aux[:n].copy_(aux)
        for i, (target, mask) in self.qsa.items():
            source, valid = qsa_memory(i)
            width = source.shape[1]
            # Masking logits alone cannot prevent a stale NaN in values.
            target[:n, width:].zero_()
            mask[:n, width:].zero_()
            target[:n, :width].copy_(source)
            mask[:n, :width].copy_(valid)
        for i, (state, boundary) in self.gdn.items():
            state[:n].copy_(gdn_memory[i][0])
            boundary[:n].copy_(gdn_memory[i][1])


class DraftGraphs(CudaGraphManager):
    # V2 discovers instances of CudaGraphManager on the speculator to release
    # the profiling graphs before allocating real KV. Keep all buffers here.
    def capture_draft(self, model, limit):
        self.inputs = DraftInputs(limit, self.device)
        self.sizes = sorted({n for n in (1, 2, 4, 8, limit) if n <= limit})
        self.outputs = {}
        self.pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for n in reversed(self.sizes):
                for _ in range(2):
                    self.inputs.forward(model, n)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                    self.outputs[n] = self.inputs.forward(model, n)
                self.graphs[n] = graph
        current.wait_stream(stream)

    def replay_draft(self, tokens, positions, **kwargs):
        n = len(tokens)
        bucket = next(size for size in self.sizes if size >= n)
        self.inputs.stage(tokens, positions, **kwargs)
        self.graphs[bucket].replay()
        # The caller copies this view before the next replay on this stream.
        return self.outputs[bucket][:n]
