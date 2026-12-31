# SPDX-License-Identifier: Apache-2.0
"""V2 Decode calibration. Snapshot Core's target counters outside graph replay."""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from .static_eplb_record import _MarkerAction, _atomic_write, _marker_action


def _reserve_prefix(value, group):
    """Each Decode rank writes blocks, possibly on a different filesystem."""
    from .static_eplb_runtime import StaticEplbError

    lock = None
    error = None
    try:
        path = Path(value).expanduser().absolute()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Reserve before scanning: a prior writer may finish just before
        # we acquire its slot. Never unlink a competing rank's lock.
        candidate = path.with_name(f'.{path.name}.ep{group.rank_in_group}.lock')
        try:
            candidate.touch(exist_ok=False)
        except FileExistsError as exc:
            raise StaticEplbError(f'Decode calibration prefix already reserved: {path}') from exc
        lock = candidate
        pattern = re.compile(re.escape(path.name) + r'\.step[0-9]+\.ep[0-9]+\.npz')
        existing = next((p for p in path.parent.iterdir() if pattern.fullmatch(p.name)), None)
        if existing is not None:
            raise StaticEplbError(f'Decode calibration prefix already in use: {existing}')
    except Exception as exc:
        error = exc

    # A local failure must stop all peers before any forward can write data.
    try:
        if torch.distributed.is_initialized():
            failed = torch.tensor([int(error is not None)], dtype=torch.int32, device='cpu')
            torch.distributed.all_reduce(failed, group=group.cpu_group)
            if failed.item() and error is None:
                raise StaticEplbError('Decode calibration prefix rejected on another EP rank')
        if error is not None:
            raise error
    except BaseException:
        if lock is not None:
            lock.unlink(missing_ok=True)
        raise
    return path, lock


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

        group = get_ep_group()
        self.rank = group.rank_in_group
        self.start = Path(options.record_start_file).expanduser() if options.record_start_file else None
        # Core counts physical IDs. Tag non-identity blocks so offline tools
        # cannot silently mistake them for logical expert histograms.
        self.metadata = {} if layout is None else {'physical_to_logical': layout.numpy()}
        self.load = load
        self.rows = state.num_unpadded_tokens_tensors[0]
        self.block = load.new_empty((options.record_step_interval, *load.shape))
        self.step = 0
        self.real_rows: list[int] = []
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self._closed = False
        self._aborted = False
        self.path, self._lock = _reserve_prefix(options.expert_map_record_path, group)

    def _save(self, path, ready, host, real_rows, final_step=0):
        ready.synchronize()  # background writer only, never the replay thread
        data = BytesIO()
        counts = host.numpy()
        rows = np.asarray(real_rows, dtype=np.int32)
        # The counts and the CPU batch metadata must describe the same step.
        # Ignore idle steps and warmups even if a capture touched the buffer.
        counts[rows == 0] = 0
        # prepare_inputs precedes the forward. A missing or partial Top-6
        # histogram invalidates the entire trace, even in an earlier block.
        expected = rows[:, None].astype(np.int64) * 6
        if not np.all(counts.sum(axis=-1, dtype=np.int64) == expected):
            self._aborted = True
            logging.getLogger(__name__).warning('Incomplete Decode Top-6 counts in %s', path)
        # Only the last atomic block seals this rank's trace. Offline readers
        # must see the same nonzero final step on all ranks before planning.
        np.savez_compressed(data, counts=counts, decode_rows=rows,
                            final_step=0 if self._aborted else final_step, **self.metadata)
        _atomic_write(path, data.getvalue())

    def begin_step(self, rows):
        if self._closed:
            raise RuntimeError('Decode recorder is closed')
        if self.start is not None:
            # Even idle ranks join the decision. Waiting is not a trace step.
            if _marker_action(self.start) != _MarkerAction.RECORD:
                self.load.zero_()
                self.rows.zero_()
                return
            self.start = None
        self._snapshot()
        self.load.zero_()
        self.rows.fill_(rows)
        self.real_rows.append(rows)
        self.step += 1

    def _snapshot(self, *, final=False):
        n = len(self.real_rows)
        if not n:
            return
        flush = final or n == len(self.block)
        # Reject a busy writer before consuming the last forward. Shutdown
        # can then retry the same snapshot without advancing the file suffix.
        if flush and self.pending is not None:
            if not final and not self.pending.done():
                self._aborted = True
                raise RuntimeError('Decode recorder cannot keep up; increase record_step_interval')
            self.pending.result()
        self.block[n - 1].copy_(self.load)
        if flush:
            self._flush()

    @torch.inference_mode()
    def close(self):
        """Snapshot the last forward and wait for every write on this rank."""
        if self._closed:
            return
        self._closed = True
        try:
            self._snapshot(final=True)
            if self.pending is not None:
                self.pending.result()
        finally:
            self.writer.shutdown(wait=True)
            self._lock.unlink(missing_ok=True)

    def _flush(self):
        block = self.block[:len(self.real_rows)]
        host = torch.empty_like(block, device='cpu', pin_memory=True)
        host.copy_(block, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        path = Path(f'{self.path}.step{self.step:09d}.ep{self.rank}.npz')
        final_step = self.step if self._closed else 0
        self.pending = self.writer.submit(self._save, path, ready, host, self.real_rows, final_step)
        self.real_rows = []
