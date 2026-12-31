# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Calibration recording that turns observed routing load into an offline map.

A calibration run keeps the identity placement, so routing stays numerically
equal to a run without static EPLB, and only switches on the load counters Core's
routing kernel already maintains. At a fixed step interval the per-rank counters
are summed across the EP group and handed to Core's own rebalancing policy, so
the produced placement is the same kind of artifact the vLLM EPLB lifecycle would
have proposed. The file is rewritten in full each time and validated before it
replaces the previous one, so whenever the operator stops the server the map on
disk is complete and loadable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
import weakref
from collections import Counter
from enum import IntEnum
from pathlib import Path

import torch

from .static_eplb import StaticEplbPlan

_OFFLINE_EPLB_FORMAT = 'vllm_offline_eplb_physical_to_logical_by_model'


def propose_rows(load: torch.Tensor, *, num_physical: int, num_groups: int,
                 num_nodes: int, num_ranks: int) -> tuple[tuple[int, ...], ...]:
    """Run Core's rebalancing policy over cumulative logical-expert load."""
    from vllm.distributed.eplb.policy import EPLB_POLICIES, EplbStats

    if load.ndim != 2:
        raise ValueError('calibration load must be [layers, num_logical_experts]')
    if num_physical % num_ranks != 0:
        raise ValueError(
            f'num_physical_experts {num_physical} must be divisible by '
            f'num_ranks {num_ranks}')
    stats = EplbStats(
        global_expert_load_window=load.detach().to(device='cpu'),
        num_replicas=num_physical,
        num_groups=max(1, int(num_groups)),
        num_nodes=num_nodes,
        num_gpus=num_ranks,
    )
    proposal = EPLB_POLICIES['default']().rebalance_experts(stats)
    rows = proposal.detach().to(device='cpu').tolist()
    return tuple(tuple(int(value) for value in row) for row in rows)


def _document(rows, *, model_key: str, model_name: str, num_logical: int,
              num_redundant: int) -> dict:
    return {
        'version': 2,
        'format': _OFFLINE_EPLB_FORMAT,
        'model_maps': {
            model_key: {
                'record_kind': 'proposal',
                'model_name': model_name,
                'model_class': model_key,
                'num_moe_layers': len(rows),
                'num_logical_experts': num_logical,
                'num_physical_experts': num_logical + num_redundant,
                'num_redundant_experts': num_redundant,
                'physical_to_logical_map': [list(row) for row in rows],
            }
        },
    }


def write_offline_map(path, rows, *, model_key: str, model_name: str,
                      num_logical: int, num_redundant: int) -> str:
    """Validate a proposal and atomically replace the map file. Returns its sha256."""
    output = Path(path).expanduser()
    raw, digest = _prepare_offline_map(output, rows, model_key=model_key, model_name=model_name,
                                       num_logical=num_logical, num_redundant=num_redundant)
    _atomic_write(output, raw)
    return digest


def _prepare_offline_map(output, rows, *, model_key, model_name, num_logical, num_redundant):
    payload = json.dumps(_document(rows, model_key=model_key, model_name=model_name,
                                   num_logical=num_logical,
                                   num_redundant=num_redundant), sort_keys=True)
    raw = payload.encode()
    digest = hashlib.sha256(raw).hexdigest()
    # Build the plan the loader would build, so an unusable proposal is rejected
    # here instead of at the next deployment.
    StaticEplbPlan(
        model_key=model_key,
        model_name=model_name,
        source_path=str(output.resolve().parent / output.name),
        source_sha256=digest,
        record_kind='proposal',
        _map_values=tuple(rows),
        num_logical_experts=num_logical,
        num_physical_experts=num_logical + num_redundant,
        num_redundant_experts=num_redundant,
    )
    return raw, digest


def _atomic_write(output: Path, raw: bytes) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f'.{output.name}.',
                                                  suffix='.tmp', dir=output.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'wb') as destination:
            destination.write(raw)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, output)
        directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def writer_lock_path(output: Path) -> Path:
    # The map and summary are replaced by rename. The lock inode must stay
    # stable across publications, including after the writer exits.
    return output.with_name(f'.{output.name}.eplb.lock')


def load_summary_path(cfg, output: Path) -> Path | None:
    """The optional calibration artifact shared by path validation and publication."""
    from .models.hy4_standard.pd_policy import is_standard_vl_target

    model = getattr(cfg, 'model_config', None)
    fp8_v41_mega = (
        getattr(model, 'quantization', None) == 'hcu_dsv41_channel_fp8'
        and getattr(getattr(cfg, 'kernel_config', None), 'moe_backend', None)
        == 'deep_gemm_mega_moe'
    )
    if fp8_v41_mega or is_standard_vl_target(getattr(model, 'hf_config', None)):
        return output.with_name(output.name + '.load.json')
    return None


def summarize_load(load, rows, *, num_ranks):
    """Observed identity counts and a uniform-replica estimate, never a replay."""
    if load.ndim != 2 or type(num_ranks) is not int or num_ranks < 1:
        raise ValueError('load summary requires [layers, experts] and positive ranks')
    values = load.detach().to(device='cpu').tolist()
    logical = load.shape[1]
    if not logical or len(rows) != len(values):
        raise ValueError('load summary layer/expert extent mismatch')
    identity, proposed = [], []
    for counts, row in zip(values, rows):
        if any(not math.isfinite(x) or x < 0 for x in counts):
            raise ValueError('load summary requires finite nonnegative counts')
        replicas = Counter(row)
        if (not row or len(row) % num_ranks
                or set(replicas) != set(range(logical))):
            raise ValueError('load summary requires complete divisible placement rows')
        base, remainder = divmod(logical, num_ranks)
        start = 0
        rank_load = []
        for rank in range(num_ranks):
            end = start + base + (rank < remainder)
            rank_load.append(float(sum(counts[start:end])))
            start = end
        identity.append(rank_load)
        width = len(row) // num_ranks
        proposed.append([sum(counts[expert] / replicas[expert]
                             for expert in row[rank*width:(rank+1)*width])
                         for rank in range(num_ranks)])

    def ratios(layers):
        return [max(row) * num_ranks / sum(row) if sum(row) else 0.
                for row in layers]

    return {
        'logical_expert_load': values,
        'identity_rank_load': identity,
        'proposed_rank_load_estimate': proposed,
        'identity_max_over_mean_by_layer': ratios(identity),
        'proposed_max_over_mean_estimate_by_layer': ratios(proposed),
        'proposed_load_is_measured': False,
        'estimate_assumption': 'Each logical expert load is split evenly across its replicas.',
    }


class _MarkerAction(IntEnum):
    SKIP = 0
    RECORD = 1
    FLUSH = 2
    READ_FAILED = 3


def _marker_present(path: Path) -> bool:
    # Path.is_file() suppresses all OSErrors on Python 3.14. Only a missing
    # marker is expected while waiting for the operator to create it.
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:
        return False


class RecordSession:
    """Accumulating load counters and the periodic proposal writer.

    Core's routing kernel adds into ``expert_load`` on every forward, so the
    counters are cumulative for the whole calibration run and are never zeroed.
    """

    def __init__(self, *, model, cfg, options, load, unpadded, num_logical,
                 num_groups, model_key, logger=None):
        # The model owns this session. Do not retain it in a reference cycle
        # that could delay releasing a periodic writer after unloading.
        self._release_writer = None
        self.cfg = cfg
        self.options = options
        self.load = load
        self.unpadded = unpadded
        self.num_logical = num_logical
        self.num_groups = num_groups
        self.model_key = model_key
        record_start_file = getattr(options, 'record_start_file', None)
        self.start_file = Path(record_start_file) if record_start_file is not None else None
        record_flush_file = getattr(options, 'record_flush_file', None)
        self.flush_file = Path(record_flush_file) if record_flush_file is not None else None
        self._flush_requested = False
        self._finalized = False
        self._forward_failed = False
        self._empty_rank = False
        self._periodic_steps = 0
        self.steps = 0
        self.writes = 0
        self.last_sha256 = None
        self._logger = logger

    def _claim_writer(self, output: Path) -> None:
        self._require_valid_load()
        if self._finalized:
            raise RuntimeError('Static EPLB calibration is closed')
        if self._release_writer is not None:
            return
        import fcntl

        output.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(writer_lock_path(output), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        release = weakref.finalize(self, os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as exc:
            release()
            if isinstance(exc, BlockingIOError):
                raise RuntimeError(
                    f'Static EPLB output already has an active writer: {output}') from exc
            raise
        self._release_writer = release

    def close(self, *, failed_forward: bool = False) -> None:
        """Stop publishing and let another calibration reuse this output."""
        if failed_forward:
            self._forward_failed = True
        else:
            self._finalized = True
        if self._release_writer is not None:
            self._release_writer()

    def _read_markers(self, has_attention: bool) -> _MarkerAction:
        if not has_attention:
            return _MarkerAction.SKIP
        if self.flush_file is not None and _marker_present(self.flush_file):
            return _MarkerAction.FLUSH
        if self.start_file is not None and not _marker_present(self.start_file):
            return _MarkerAction.SKIP
        return _MarkerAction.RECORD

    def _marker_action(self, has_attention: bool) -> _MarkerAction:
        """Share one marker decision with the whole EP group, including empty ranks."""
        if ((self.start_file is None and self.flush_file is None)
                or not torch.distributed.is_initialized()):
            return self._read_markers(has_attention)

        from vllm.distributed import get_ep_group

        group = get_ep_group()
        # Both markers can change or become unreadable during prepare().
        # The leader must enter the same broadcast even if stat() fails.
        action = _MarkerAction.SKIP
        error = None
        if group.rank_in_group == 0:
            try:
                action = self._read_markers(has_attention)
            except OSError as exc:
                action = _MarkerAction.READ_FAILED
                error = exc
        flag = torch.tensor([int(action)], dtype=torch.int32, device='cpu')
        torch.distributed.broadcast(flag, src=group.ranks[0], group=group.cpu_group)
        action = _MarkerAction(flag.item())
        if action == _MarkerAction.READ_FAILED:
            raise RuntimeError('Static EPLB calibration marker read failed on EP rank 0') from error
        return action

    def _require_valid_load(self) -> None:
        if self._forward_failed:
            raise RuntimeError(
                'Static EPLB load may be partial after a failed forward. '
                'Restart calibration before recording or publishing a map.')

    def prepare(self, num_rows: int) -> bool:
        """Publish this forward's real token count before the routers run.

        Core's routing kernel only accumulates rows below
        ``num_unpadded_tokens``; left at zero it records nothing at all. The
        vLLM lifecycle refreshes this from ``EplbState.prepare_forward``, which
        a plugin-owned placement never reaches, so it is filled here instead.
        Padding rows and memory-profile forwards add no expert load. Return whether
        this rank must call step() after the forward, even with no local rows.
        """
        from vllm.forward_context import get_forward_context

        self._require_valid_load()
        context = get_forward_context()
        target = self.unpadded[0]
        if self._finalized:
            target.zero_()
            return False
        has_attention = context.attn_metadata is not None
        action = self._marker_action(has_attention)
        self._flush_requested = action == _MarkerAction.FLUSH
        if action != _MarkerAction.RECORD:
            target.zero_()
            return self._flush_requested
        # Count local forwards before masking padding. A padding-only batch
        # advances steps with zero routed tokens, avoiding a device sync.
        # Even ranks with no input rows must join periodic reductions.
        self._empty_rank = not has_attention or num_rows == 0
        if self._empty_rank:
            target.zero_()
            return self.flush_file is None
        if getattr(context, 'ubatch_slices', None):
            raise ValueError(
                'static EPLB calibration does not support DBO/ubatching: '
                'per-ubatch token ranges would need per-ubatch counters')
        padding = getattr(context, 'is_padding', None)
        if padding is None:
            target.fill_(int(num_rows))
            return True
        # Stay on device: a host sync here would serialize every forward.
        real = padding[:num_rows].logical_not().sum()
        target.copy_(real.to(dtype=target.dtype), non_blocking=True)
        return True

    def step(self) -> None:
        self._require_valid_load()
        if self._finalized:
            return
        if self._flush_requested:
            self._flush_requested = False
            self.flush(terminal=True)
            self._finalized = True
            return
        if not self._empty_rank:
            self.steps += 1
        if self.flush_file is not None:
            return
        # The periodic cadence includes ranks with no local input rows.
        self._periodic_steps += 1
        if self._periodic_steps % self.options.record_step_interval == 0:
            self.flush()

    def flush(self, *, terminal: bool = False) -> str | None:
        """Sum load across EP ranks and rewrite the proposal from rank 0."""
        from vllm.distributed import get_ep_group

        self._require_valid_load()
        if self._finalized:
            return None
        group = get_ep_group()
        if self.flush_file is not None:
            # A terminal flush stays outside the device collective sequence
            # used by the workload's persistent MegaMoE kernels.
            total = self.load.detach().to(device='cpu', dtype=torch.int64, copy=True)
            reduce_group = group.cpu_group
        else:
            total = self.load.detach().clone()
            reduce_group = group.device_group
        distributed = torch.distributed.is_initialized()
        if distributed:
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM,
                                         group=reduce_group)
        if int(total.sum().item()) == 0:
            # No routed token has been observed yet; a proposal built from an
            # all-zero load would be an arbitrary permutation, not a placement.
            if terminal:
                raise ValueError(
                    'static EPLB calibration cannot finalize: no routed tokens '
                    'across the EP group. Remove record_flush_file and collect '
                    'calibration traffic before requesting a new map.')
            return None
        device_group = group.device_group
        digest = None
        error = None
        if device_group.rank() == 0:
            try:
                digest = self._publish(total, num_ranks=device_group.size())
            except Exception as exc:
                error = exc
        if distributed:
            # Periodic writers can fail just like terminal writers. No peer
            # may advance to the next forward before it knows the outcome.
            published = torch.tensor([int(digest is not None)], dtype=torch.int32, device='cpu')
            torch.distributed.broadcast(published, src=group.ranks[0], group=group.cpu_group)
            if not published.item() and error is None:
                raise RuntimeError('Static EPLB calibration publication failed on EP rank 0')
        if error is not None:
            raise error
        if terminal:
            self.close()
        return digest

    def _publish(self, total, *, num_ranks):
        from vllm.distributed import get_node_count

        rows = propose_rows(
            total,
            num_physical=self.num_logical + self.options.num_redundant_experts,
            num_groups=self.num_groups,
            num_nodes=get_node_count(),
            num_ranks=num_ranks,
        )
        output = Path(self.options.expert_map_record_path).expanduser()
        raw, digest = _prepare_offline_map(
            output, rows,
            model_key=self.model_key,
            model_name=self.cfg.model_config.model,
            num_logical=self.num_logical,
            num_redundant=self.options.num_redundant_experts,
        )
        summary_path = load_summary_path(self.cfg, output)
        # Only EP rank zero claims the output. Contention is a publication
        # failure shared by the existing status broadcast. Retain ownership
        # between periodic writes and across retries after an I/O failure.
        self._claim_writer(output)
        if summary_path is not None:
            summary = summarize_load(total, rows, num_ranks=num_ranks)
            summary.update(map_sha256=digest, ep_rank0_steps=self.steps,
                           model_name=self.cfg.model_config.model)
            _atomic_write(summary_path,
                          json.dumps(summary, sort_keys=True, allow_nan=False).encode())
        # Publish the deployable map last. If publishing it fails after the
        # summary was written, the summary digest identifies the mismatch.
        _atomic_write(output, raw)
        self.last_sha256 = digest
        self.writes += 1
        if self._logger is not None:
            self._logger.info(
                'Static EPLB calibration wrote %s after %d local steps on EP rank 0 '
                '(write=%d sha256=%s layers=%d physical=%d redundant=%d)',
                self.options.expert_map_record_path, self.steps, self.writes,
                self.last_sha256, len(rows),
                self.num_logical + self.options.num_redundant_experts,
                self.options.num_redundant_experts)
        return digest


__all__ = [
    'RecordSession',
    'load_summary_path',
    'propose_rows',
    'write_offline_map',
]
