# SPDX-License-Identifier: Apache-2.0
"""Opt-in offline HY4 Flash EP8/EP16 placement and calibration.

Keep 512 physical slots, not a replica map. One immutable map per role.
Calibration records input routes on each worker before expert dispatch.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import threading
import time

KEY = 'hy4_flash_static_eplb'
LAYERS = tuple(range(1, 42))
EXPERTS = 512
EP = 16


def _validate_scope(cfg, options):
    if not isinstance(options, dict):
        raise ValueError(f'{KEY} requires an object')
    role = options.get('role')
    if role not in ('p', 'd'):
        raise ValueError('Flash static EPLB requires role p or d')
    additional = cfg.additional_config
    if additional.get('hcu_static_eplb') is not None:
        raise ValueError('Flash placement cannot be combined with core static EPLB')
    p = cfg.parallel_config
    model = cfg.model_config.hf_text_config
    logical = getattr(model, 'n_routed_experts', getattr(model, 'num_experts', None))
    if (model.model_type != 'hy_v4_flash' or logical != EXPERTS
            or model.num_hidden_layers != 42 or model.num_experts_per_tok != 16
            or cfg.model_config.quantization != 'compressed-tensors'
            or not p.enable_expert_parallel or p.enable_eplb
            or p.eplb_config.num_redundant_experts != 0
            or getattr(p, 'enable_ep_weight_filter', False)
            or getattr(p, 'enable_elastic_ep', False)
            or str(p.expert_placement_strategy).split('.')[-1].lower() != 'linear'
            or p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1):
        raise ValueError('Offline Flash placement requires linear W4A8 EP without EP filtering or replicas')
    if role == 'p':
        ep_size = p.prefill_context_parallel_size
        from .indexpool_dynamic_gate import ep4_producer
        if ((ep_size not in (8, 16) and not ep4_producer(cfg))
                or (additional.get('hy4_flash_supernode16') is True) != (ep_size == 16)):
            raise ValueError('Flash P placement requires PCP4/EP4, PCP8/EP8 or supernode PCP16/EP16')
        target = (ep_size, 1, 'deepep_high_throughput', 'deep_gemm_mega_moe', 'kv_producer')
    else:
        ep_size = EP
        if additional.get('hy4_flash_supernode16') is not True:
            raise ValueError('Flash D placement requires the supernode16 configuration')
        target = (1, 16, 'deepep_low_latency', 'deep_gemm', 'kv_consumer')
    actual = (p.prefill_context_parallel_size, p.data_parallel_size,
              p.all2all_backend, cfg.kernel_config.moe_backend,
              getattr(cfg.kv_transfer_config, 'kv_role', None))
    if actual != target:
        raise ValueError(f'Flash static placement does not match {role}: {actual!r}')
    return ep_size


@lru_cache(maxsize=4)
def _read_map(path, sha256, role, ep_size=EP):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('Flash placement SHA256 mismatch')
    doc = json.loads(data)
    if (doc.get('format') != 'hy4_flash_static_v1' or doc.get('role') != role
            or doc.get('model_type') != 'hy_v4_flash'
            or doc.get('num_logical_experts') != EXPERTS
            or type(doc.get('num_redundant_experts')) is not int
            or doc['num_redundant_experts'] != 0 or doc.get('ep_size') != ep_size
            or doc.get('layer_indices') != list(LAYERS)):
        raise ValueError('Flash map must match role, model, 41 target layers and 512 slots')
    rows = doc.get('physical_to_logical_map')
    if not isinstance(rows, list) or len(rows) != len(LAYERS):
        raise ValueError('Incomplete Flash placement')
    inverse = {}
    for layer, row in zip(LAYERS, rows):
        if (not isinstance(row, list) or len(row) != EXPERTS
                or any(type(i) is not int for i in row) or sorted(row) != list(range(EXPERTS))):
            raise ValueError(f'Invalid Flash permutation at layer {layer}')
        slots = [None] * EXPERTS
        for physical, logical in enumerate(row):
            slots[logical] = physical
        inverse[layer] = tuple(slots)
    return inverse


def _options(cfg):
    extra = getattr(cfg, 'additional_config', None) or {}
    if KEY not in extra:
        return None
    options = extra[KEY]
    ep_size = _validate_scope(cfg, options)
    if set(options) == {'role', 'record_dir'}:
        folder = Path(options['record_dir'])
        if not folder.is_absolute() or not folder.is_dir():
            raise ValueError('Flash calibration requires an existing absolute directory')
    elif set(options) == {'role', 'expert_map_path', 'sha256'}:
        if not Path(options['expert_map_path']).is_absolute():
            raise ValueError('Flash map must use an absolute path')
        _read_map(options['expert_map_path'], options['sha256'], options['role'], ep_size)
    else:
        raise ValueError('Supply exactly one Flash placement or calibration configuration')
    return options


def placement_for(cfg, layer_index):
    options = _options(cfg)
    if options is None or 'record_dir' in options:
        return None
    if layer_index not in LAYERS:
        raise ValueError(f'Unexpected Flash MoE layer {layer_index}')
    ep_size = _validate_scope(cfg, options)
    return _read_map(options['expert_map_path'], options['sha256'], options['role'], ep_size)[layer_index]


def recording_for(cfg):
    options = _options(cfg)
    return bool(options and 'record_dir' in options)


def record_counts(counter, ids):
    """Static-shape operations only. Slot zero collects the -1 padding sentinel."""
    import torch
    index = ids.reshape(-1).to(torch.int64) + 1
    counter.scatter_add_(0, index, torch.ones_like(index, dtype=counter.dtype))


class _Session:
    """Snapshot only on explicit markers, outside warmup/capture and after draining."""

    def __init__(self, options, device, rank):
        import torch
        self.role = options['role']
        self.folder = Path(options['record_dir'])
        self.rank = rank
        self.counts = torch.zeros((len(LAYERS), EXPERTS + 1), dtype=torch.int64, device=device)
        self.device = self.counts.device
        if any((self.folder / marker).exists() for marker in ('begin', 'end')):
            raise ValueError('Use a fresh Flash calibration directory')
        self.registered = set()

    def counter(self, layer_index):
        if layer_index not in LAYERS:
            raise ValueError('Only the Flash target MoE layers can be calibrated')
        if layer_index not in self.registered:
            self.registered.add(layer_index)
            if len(self.registered) == len(LAYERS):
                threading.Thread(target=self.watch, name='flash-calibration', daemon=True).start()
        return self.counts[layer_index - 1]

    def _write(self, kind, data):
        base = self.folder / kind
        base.mkdir(exist_ok=True)
        path = base / f'rank_{self.rank:02d}.json'
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(data, allow_nan=False) + '\n')
        tmp.replace(path)

    def snapshot(self, marker):
        import torch
        while not (self.folder / marker).is_file():
            time.sleep(.5)
        # Markers are issued after service startup, with no outstanding requests.
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            return self.counts.detach().cpu().clone()

    def watch(self):
        try:
            start = self.snapshot('begin')
            self._write('ready', dict(rank=self.rank, role=self.role))
            delta = self.snapshot('end') - start
            if (delta < 0).any().item():
                raise RuntimeError('Counter reset or overflow')
            self._write('counts', dict(model_type='hy_v4_flash', role=self.role, rank=self.rank,
                                       counts=delta[:, 1:].tolist()))
            self._write('padding', dict(rank=self.rank, slots=delta[:, 0].tolist()))
        except Exception as error:
            self._write('errors', dict(rank=self.rank, error=repr(error)))
            raise


_session = None


def get_counter(cfg, layer_index, device):
    from vllm.distributed import get_ep_group
    global _session
    options = _options(cfg)
    if not options or 'record_dir' not in options:
        raise ValueError('Flash calibration was not requested')
    group = get_ep_group()
    ep_size = _validate_scope(cfg, options)
    if group.world_size != ep_size:
        raise ValueError(f'Expected one EP{ep_size} group')
    rank = group.rank_in_group
    if _session is None:
        _session = _Session(options, device, rank)
    if (_session.rank, _session.role, _session.folder) != (rank, options['role'], Path(options['record_dir'])):
        raise ValueError('Only one Flash calibration session is allowed per worker')
    return _session.counter(layer_index)


def validate_static(cfg):
    """Reject incompatible static maps before loading any expert weights."""
    _options(cfg)
