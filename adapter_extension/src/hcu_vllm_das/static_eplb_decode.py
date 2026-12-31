# SPDX-License-Identifier: Apache-2.0
"""V2 Decode calibration. Snapshot Core's target counters outside graph replay."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from .static_eplb_record import _MarkerAction, _atomic_write, _marker_action


def decode_rows(batch):
    """Only count pure decode steps. V2 dummy batches have zero prompt lengths."""
    n = batch.num_reqs
    if not n or batch.has_prefill or not batch.prefill_len_np[:n].any():
        return 0
    # V2 JIT warmup submits scheduled requests with real prompt lengths.
    if any(r.startswith(('_warmup_', '_v2_mixed_warmup', '_sparse_mla_v2_warmup'))
           for r in batch.req_ids):
        return 0
    # Fixed verification uses a contiguous real prefix followed by graph padding.
    return batch.num_tokens


def _bind_shutdown(context):
    """Drain this target's recorder before V2 releases its model state."""
    runner = context.worker.model_runner
    recorder = getattr(getattr(runner, 'model_state', None), '_hcu_decode_recorder', None)
    if recorder is None:
        return
    original = runner.shutdown

    def shutdown():
        # Do not retain the recorder's device buffers on a stopped runner.
        if runner.shutdown is shutdown:
            runner.shutdown = original
        try:
            recorder.close()
        finally:
            original()

    runner.shutdown = shutdown


def recording_model_state(base):
    class DecodeRecordingState(base):
        def __init__(self, vllm_config, model, encoder_cache, device):
            from hcu_adapter.bridges.vllm_model_load import (
                register_post_model_load, require_post_model_load,
            )

            require_post_model_load(vllm_config)
            super().__init__(vllm_config, model, encoder_cache, device)
            self._hcu_decode_recorder = model._hcu_decode_recorder
            register_post_model_load('dsv41-decode-calibration', _bind_shutdown)

        def prepare_inputs(self, input_batch, req_states):
            inputs = super().prepare_inputs(input_batch, req_states)
            self._hcu_decode_recorder.begin_step(decode_rows(input_batch))
            return inputs

    return DecodeRecordingState


class DecodeRecorder:
    """Record aligned blocks on each rank, including zeros on idle peers.

    prepare_inputs runs before eager *and* FULL, including DP dummy forwards.
    On the same stream, save the previous step before resetting its counters.
    No file operations or extra collective inside the captured forward.
    """

    def __init__(self, options, load, state, layout=None):
        from vllm.distributed import get_ep_group

        self.rank = get_ep_group().rank_in_group
        self.path = Path(options.expert_map_record_path).expanduser().absolute()
        self.start = Path(options.record_start_file).expanduser() if options.record_start_file else None
        # Core counts physical IDs. Tag non-identity blocks so offline tools
        # cannot silently mistake them for logical expert histograms.
        self.metadata = {} if layout is None else {'physical_to_logical': layout.numpy()}
        self.load = load
        self.rows = state.num_unpadded_tokens_tensors[0]
        self.block = load.new_empty((options.record_step_interval, *load.shape))
        self.step = -1
        self.real_rows: list[int] = []
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self._closed = False

    def _save(self, path, ready, host, real_rows):
        ready.synchronize()  # background writer only, never the replay thread
        data = BytesIO()
        counts = host.numpy()
        rows = np.asarray(real_rows, dtype=np.int32)
        # The counts and the CPU batch metadata must describe the same step.
        # Ignore kernel warmups and unarmed steps even if a capture touched the buffer.
        counts[rows == 0] = 0
        np.savez_compressed(data, counts=counts, decode_rows=rows, **self.metadata)
        _atomic_write(path, data.getvalue())

    def begin_step(self, rows):
        if self._closed:
            raise RuntimeError('Decode recorder is closed')
        size = len(self.block)
        if self.step >= 0:
            self.block[self.step % size].copy_(self.load)
        self.step += 1
        self.load.zero_()
        # Idle peers must join the leader's decision before replay too.
        # Once armed, all ranks skip the marker collective permanently.
        if self.start is not None:
            if _marker_action(self.start) == _MarkerAction.RECORD:
                self.start = None
            else:
                rows = 0
        self.rows.fill_(rows)
        if self.step and self.step % size == 0:
            self._flush()
        self.real_rows.append(rows)

    @torch.inference_mode()
    def close(self):
        """Snapshot the last forward and wait for every write on this rank."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.real_rows:
                # No next begin_step() will snapshot this forward. The file
                # suffix counts completed steps, including a partial block.
                self.block[len(self.real_rows) - 1].copy_(self.load)
                self.step += 1
                self._flush(final=True)
            if self.pending is not None:
                self.pending.result()
        finally:
            self.writer.shutdown(wait=True)

    def _flush(self, *, final=False):
        if self.pending is not None:
            if not final and not self.pending.done():
                raise RuntimeError('Decode recorder cannot keep up; increase record_step_interval')
            self.pending.result()
        block = self.block[:len(self.real_rows)]
        host = torch.empty_like(block, device='cpu', pin_memory=True)
        host.copy_(block, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        path = Path(f'{self.path}.step{self.step:09d}.ep{self.rank}.npz')
        self.pending = self.writer.submit(self._save, path, ready, host, self.real_rows)
        self.real_rows = []
