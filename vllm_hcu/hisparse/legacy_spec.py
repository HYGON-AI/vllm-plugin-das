# SPDX-License-Identifier: Apache-2.0
"""Native type checks with upstream manager-owned block-table sizing."""
from dataclasses import dataclass, field, fields

from vllm.v1 import kv_cache_interface as native
from .upstream import interface as api


class _Sizing:
    @property
    def prefix_cacheable(self):
        return self._hcu_group.prefix_cacheable

    def max_num_blocks_per_req(self, config, max_len):
        return self._hcu_group.max_num_blocks_per_req(config, max_len)


@dataclass(frozen=True, kw_only=True)
class MambaSpec(_Sizing, native.MambaSpec):
    _hcu_group: object = field(default=None, repr=False, compare=False, hash=False)


@dataclass(frozen=True, kw_only=True)
class MLAAttentionSpec(_Sizing, native.MLAAttentionSpec):
    _hcu_group: object = field(default=None, repr=False, compare=False, hash=False)


@dataclass(frozen=True, kw_only=True)
class FullAttentionSpec(_Sizing, native.FullAttentionSpec):
    _hcu_group: object = field(default=None, repr=False, compare=False, hash=False)


def group_spec(group):
    spec = next(iter(group.kv_cache_specs.values()))
    if isinstance(spec, api.MambaSpec):
        cls = MambaSpec
    elif isinstance(spec, api.MLAAttentionSpec):
        cls = MLAAttentionSpec
    elif isinstance(spec, api.AttentionSpec):
        cls = FullAttentionSpec
    else:
        from .alignment import LegacyGroupSpec
        return LegacyGroupSpec(group)
    values = {f.name: getattr(spec, f.name) for f in fields(cls)
              if f.init and hasattr(spec, f.name)}
    values['_hcu_group'] = group
    if cls is MambaSpec:
        params = group.manager_config.params
        values.update(mamba_cache_mode='align' if params.enable_prefix_caching else 'none',
            num_speculative_blocks=params.num_speculative_blocks,
            num_prefill_checkpoint_blocks=params.num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment=params.prefill_checkpoint_alignment)
    if 'kv_quant_mode' in values:
        values['kv_quant_mode'] = native.KVQuantMode(int(values['kv_quant_mode']))
    return cls(**values)
