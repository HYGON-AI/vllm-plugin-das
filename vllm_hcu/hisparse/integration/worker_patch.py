# SPDX-License-Identifier: Apache-2.0
"""Lazy cache descriptors and selected-row host shadows for connector workers."""
from dataclasses import dataclass

import torch

from ..decode_step import residency_enabled
from ..device_adapter import DeviceTensorPolicy, PackedRowLayout, integer_tensor, synchronize_tensors
from ..engine_hooks import WorkerEngineHooks
from ..runtime import PagedCacheView
from ..sparse_gather import HostRowSource, get_row_source, register_row_source
from .attention_patch import register_layer_context, layer_context


@dataclass
class LayerDescriptor:
    name: str
    tensor: object
    block_size: int
    layout: object = None
    rows: object = None
    width: int | None = None
    num_rows: int | None = None

    @property
    def device(self): return getattr(self.tensor, 'device', None)

    @property
    def dtype(self): return getattr(self.tensor, 'dtype', None)

    def error(self, why):
        return ValueError(f'HiSparse layer {self.name}: shape={getattr(self.tensor,"shape",None)}, '
                          f'dtype={self.dtype}, device={self.device}: {why}')

    def bind(self, row_width=None):
        """Describe strides without reading/copying cache payloads."""
        cache = self.tensor
        if not isinstance(cache, torch.Tensor):
            raise self.error('expected a tensor; compound cache requires a layer view')
        DeviceTensorPolicy.require_cpu(cache, self.name)
        if cache.ndim == 4:
            if cache.shape[1] == 1:cache=cache.squeeze(1)
            elif cache.shape[2] == 1:cache=cache.squeeze(2)
        if cache.requires_grad:
            raise self.error('KV rows must not require gradients')
        if self.rows is not None:
            if row_width is not None and row_width != self.width:
                raise self.error('row-width hint disagrees with bound layout')
            return self.rows
        if cache.ndim == 1:
            if row_width is None or row_width <= 0 or cache.numel() % row_width:
                raise self.error('flat storage requires an exact positive row_width hint')
            if cache.stride(0) != 1:
                raise self.error('flat storage must have unit element stride')
            rows = cache.view(-1, row_width)
        elif cache.ndim == 2:
            rows = cache
        elif cache.ndim == 3:
            blocks, size, width = cache.shape
            if size <= 0 or width <= 0 or cache.stride(1) <= 0 or cache.stride(0) % cache.stride(1):
                raise self.error('paged block stride does not address whole rows')
            stride_rows = cache.stride(0) // cache.stride(1)
            if stride_rows < size:
                raise self.error('paged blocks overlap')
            count = (blocks-1)*stride_rows+size if blocks else 0
            rows = torch.as_strided(cache, (count,width), (cache.stride(1),cache.stride(2)),cache.storage_offset())
            if cache.dtype in (torch.uint8,torch.int8,torch.float16) and size == self.block_size:
                try:
                    self.layout = PackedRowLayout.from_paged_view(
                        PagedCacheView(cache,cache,size,stride_rows),
                        'fp16' if cache.dtype == torch.float16 else 'fp8_ds_mla')
                except ValueError:
                    pass  # selected-row access still supports column-strided CPU views
        else:
            raise self.error('supported cache shapes are flat, [rows,width], or [blocks,block_size,width]')
        if rows.shape[1] <= 0:
            raise self.error('row width is empty')
        if row_width is not None and rows.shape[1] != row_width:
            raise self.error('row-width hint disagrees with tensor shape')
        self.rows, self.width, self.num_rows = rows, rows.shape[1], rows.shape[0]
        if self.layout is None and rows.is_contiguous() and rows.shape[0] % self.block_size == 0:
            if cache.dtype in (torch.uint8,torch.int8,torch.float16):
                pages=rows.view(-1,self.block_size,self.width)
                self.layout=PackedRowLayout.from_paged_view(PagedCacheView(pages,pages,self.block_size,self.block_size),
                    'fp16' if cache.dtype == torch.float16 else 'fp8_ds_mla')
        return rows

    def indices(self, ids):
        rows=self.bind()
        integer_tensor(ids, 'requested rows')
        ids=ids.to('cpu',dtype=torch.int64).flatten()
        if bool(((ids<0)|(ids>=rows.shape[0])).any()): raise self.error('requested row out of range')
        if self.layout is not None: self.layout.validate_rows(ids)
        return ids

    def read(self, ids):
        ids=self.indices(ids)
        return self.rows.index_select(0,ids.to(self.rows.device)).to('cpu',non_blocking=False)

    def write(self, ids, values):
        ids=self.indices(ids)
        self.rows.index_copy_(0,ids.to(self.rows.device),values.to(self.rows.device,non_blocking=False))
        synchronize_tensors(self.rows)


class WorkerIntegration(WorkerEngineHooks):
    def __init__(self, *, block_size, host_capacity, host_pool=None):
        super().__init__(block_size=block_size,host_capacity=host_capacity,host_pool=host_pool)
        self.runtime_state=None
        self.residency_layers=None
        self.layer_groups={}
        self.contexts={}
        self._descriptors={}
        self.layers={}
        self._valid_host={}
        self._host_offset=0
        self._paged_host_views={}
        self.gpu_to_cpu_bytes = 0
        self.cpu_to_gpu_bytes = 0
        self.reclaim_block_tables = {}

    def register_kv_caches(self, kv_caches):
        if not residency_enabled(): return
        # Placement is checked, but no row is read, validated, copied or allocated.
        for name,cache in kv_caches.items():
            if isinstance(cache,torch.Tensor): DeviceTensorPolicy.require_cpu(cache,name)
        self.close()
        self.caches=dict(kv_caches)
        self.layer_groups={name:0 for name in self.caches}
        for name,cache in self.caches.items():
            descriptor=LayerDescriptor(name,cache,self.block_size)
            self.layers[name]=descriptor
            self._row_maps[name]={}
            self._valid_host[name]=set()
            if isinstance(cache,torch.Tensor): self._previous[name]=get_row_source(cache)
            try: descriptor.bind()
            except ValueError:
                pass  # unknown layout is diagnosed only if rows are requested
            self._context(name)

    def _context(self,name):
        desc=self.layers[name]
        if isinstance(desc.tensor,torch.Tensor):
            context=self.contexts.setdefault(name,dict(layout=desc.layout,host_source=None,residency_plan=None,
                row_loader=lambda ids, name=name:self.request_rows(name,ids,refresh=False),
                paged_row_loader=lambda ids,kv=None,name=name:self.request_paged_rows(name,ids,kv),
                layout_resolver=lambda kv, name=name:self._resolve_layout(name,kv)))
            context['layout']=desc.layout
            register_layer_context(desc.tensor,context)

    def _resolve_layout(self,name,kv):
        desc=self.layers[name]
        if kv.ndim < 2:raise desc.error('forward cache must supply a row width')
        desc.bind(kv.shape[-1])
        if desc.layout is None:raise desc.error('cache has no packed attention layout')
        self._context(name)
        return desc.layout

    def _host(self,name):
        if name in self.host_views: return self.host_views[name]
        desc=self.layers[name];desc.bind()
        size=self.host_capacity*self.block_size*desc.width*desc.tensor.element_size()
        backing=getattr(self.host_pool,'backing',None)
        if backing is None:
            host=torch.empty(self.host_capacity*self.block_size,desc.width,dtype=desc.dtype)
        else:
            raw=backing.view(torch.uint8).flatten()
            item=desc.tensor.element_size()
            offset=(self._host_offset+item-1)//item*item
            if offset+size>raw.numel(): raise desc.error(f'host pool needs {offset+size} bytes, has {raw.numel()}')
            host=raw[offset:offset+size].view(desc.dtype).view(-1,desc.width)
            self._host_offset=offset+size
        self.host_views[name]=host
        return host

    def _publish(self,name,*,identity=False):
        if name not in self.host_views: return
        mapping=self._row_maps[name]
        ids=torch.tensor(sorted(mapping),dtype=torch.int64)
        slots=torch.tensor([mapping[r] for r in ids.tolist()],dtype=torch.int64)
        source=HostRowSource(ids,self.host_views[name].index_select(0,slots))
        self.sources[name]=source
        register_row_source(self.caches[name],source)
        if name in self.contexts: self.contexts[name]['host_source']=source

    def request_rows(self,name,row_ids,*,row_width=None,host_row_ids=None,refresh=True):
        """Fetch only selected physical rows, preserving explicit host-slot ownership."""
        if not residency_enabled(): return None
        desc=self.layers[name];desc.bind(row_width);ids=desc.indices(row_ids)
        if host_row_ids is None:
            slots=torch.tensor([self._row_maps[name].get(r,r) for r in ids.tolist()],dtype=torch.int64)
        else:
            integer_tensor(host_row_ids);slots=host_row_ids.to('cpu',dtype=torch.int64).flatten()
        if slots.shape!=ids.shape or bool(((slots<0)|(slots>=self.host_capacity*self.block_size)).any()):
            raise desc.error('requested host row is out of range')
        if ids.numel():
            host=self._host(name)
            needed=torch.tensor([refresh or int(s) not in self._valid_host[name] for s in slots],dtype=torch.bool)
            if bool(needed.any()):
                host.index_copy_(0,slots[needed],desc.read(ids[needed]))
                self._valid_host[name].update(slots[needed].tolist())
            slot_set=set(slots.tolist()); row_set=set(ids.tolist())
            self._row_maps[name]={r:h for r,h in self._row_maps[name].items() if h not in slot_set or r in row_set}
            for row,slot in zip(ids.tolist(),slots.tolist()): self._row_maps[name][row]=slot
            self._context(name);self._publish(name)
        return self.sources.get(name)

    def request_paged_rows(self,name,row_ids,cache_view=None):
        """Synchronous selected-row shadow for native block*size FP8 indices.

        Mixed BLHNC blocks may have byte strides not divisible by row width.
        Index both block and offset directly; never reshape the full device KV.
        Engine write backing is retained; this adapter stages selected rows only.
        """
        if not residency_enabled():return None
        desc=self.layers[name]
        cache=desc.tensor if cache_view is None else cache_view
        DeviceTensorPolicy.require_cpu(cache,name)
        if (not isinstance(cache,torch.Tensor) or cache.ndim!=3
                or cache.dtype not in (torch.uint8,torch.int8)
                or cache.data_ptr()!=desc.tensor.data_ptr()):
            raise desc.error('native FP8 forward requires a matching [blocks,size,packed_width] byte view')
        integer_tensor(row_ids,'native paged rows')
        ids=torch.unique(row_ids.to('cpu',dtype=torch.int64),sorted=True)
        count=cache.shape[0]*cache.shape[1];width=cache.shape[2]
        if bool(((ids<0)|(ids>=count)).any()):raise desc.error('native paged row out of range')
        if not ids.numel():return HostRowSource(ids,torch.empty(0,width,dtype=cache.dtype))
        if name not in self._paged_host_views:
            count=min(count,self.host_capacity*self.block_size)
            size=count*width*cache.element_size()
            backing=getattr(self.host_pool,'backing',None)
            if backing is None:
                host=torch.empty(count,width,dtype=cache.dtype)
            else:
                raw=backing.view(torch.uint8).flatten()
                offset=self._host_offset
                if offset+size>raw.numel():raise desc.error(f'selected-row shadow needs {offset+size} host bytes, pool has {raw.numel()}')
                host=raw[offset:offset+size].view(cache.dtype).view(count,width)
                self._host_offset=offset+size
            self._paged_host_views[name]=host
        host=self._paged_host_views[name]
        if int(ids[-1])>=len(host):raise desc.error('physical rows exceed configured host shadow capacity')
        device_ids=ids.to(cache.device)
        values=cache[device_ids//cache.shape[1],device_ids%cache.shape[1]].to('cpu',non_blocking=False)
        host.index_copy_(0,ids,values)
        source=HostRowSource(ids,host.index_select(0,ids))
        self.sources[name]=source
        register_row_source(desc.tensor,source)
        self.copied_rows+=ids.numel()
        return source

    def set_layer_groups(self,groups):
        if residency_enabled():
            if set(groups)!=set(self.caches) or any(not isinstance(g,int) or g<0 for g in groups.values()):
                raise ValueError('one non-negative resident group per layer is required')
            self.layer_groups=dict(groups)

    def bind_reclaim_tables(self, manager, group_indices):
        """CPU protocol tables; live executors must publish InputBatch too."""
        groups = tuple(group_indices)
        layers = self.residency_layers or self.layer_groups
        if set(layers.values()) != set(range(len(groups))):
            raise ValueError('reclaim publisher requires every resident layer group')
        for name in layers:
            self.layers[name].bind()
        native = manager.coordinator.single_type_managers
        requests = set().union(*(set(native[g].req_to_blocks) for g in groups))
        self.reclaim_block_tables = {
            rid: list(zip(*(tuple(b.block_id for b in native[g].req_to_blocks[rid]) for g in groups)))
            for rid in requests}

    def publish_reclaim_page(self, rid, page, ids, host_block):
        table = self.reclaim_block_tables[rid]
        previous = table[page]
        layers = self.residency_layers or self.layer_groups
        for name, group in layers.items():
            if group >= len(ids):
                raise ValueError('reclaim publication omits a worker group')
            slots = range(host_block * self.block_size, (host_block + 1) * self.block_size)
            if ids[group] and any(slot not in self._valid_host[name] for slot in slots):
                raise ValueError('reclaim publication requires initialized host bytes')
        for name, group in layers.items():
            mapping = self._row_maps[name]
            slots = range(host_block * self.block_size, (host_block + 1) * self.block_size)
            for row in [row for row, slot in mapping.items() if slot in slots]:
                del mapping[row]
            for row in range(previous[group] * self.block_size, (previous[group] + 1) * self.block_size):
                mapping.pop(row, None)
            if ids[group]:
                mapping.update({ids[group] * self.block_size + i: host_block * self.block_size + i
                                for i in range(self.block_size)})
            self._publish(name)
            self.contexts[name]['host_source'] = self.sources.get(name)
        table[page] = tuple(ids)

    def start_load_kv(self,metadata):
        if not residency_enabled() or metadata is None:return
        snapshot=getattr(metadata,'runtime_state',None)
        if snapshot is not None:
            snapshot.validate()
            if snapshot.block_size!=self.block_size:raise ValueError('worker runtime block geometry mismatch')
            if snapshot.residency.shape[0]>1 and set((self.residency_layers or self.layer_groups).values())!=set(range(snapshot.residency.shape[0])):
                raise ValueError('configure every resident group before multi-group copies')
        transfers=metadata.command.page_transfers if metadata.command else []
        if getattr(metadata,'late_topk',False) and not transfers:
            # Source rows may be uninitialized until native prefill/write kernels
            # run. The eager FP8 boundary fetches only actual selected rows.
            self.runtime_state=snapshot
            for context in self.contexts.values():context['residency_plan']=metadata
            return
        if len({t.transfer_id for t in transfers})!=len(transfers):raise ValueError('duplicate transfer IDs')
        for t in transfers:
            if t.transfer_id in self._descriptors and self._descriptors[t.transfer_id]!=t:raise ValueError('transfer ID descriptor changed')
        pending=[t for t in transfers if t.transfer_id not in self._applied]
        # A metadata-only/blocked step must not eagerly touch any layer payload.
        required={}
        for layer,name in enumerate(self.caches):
            if self.residency_layers is not None and name not in self.residency_layers: continue
            group=(self.residency_layers or self.layer_groups)[name]
            if (snapshot is None and pending and len(pending[0].resident_block_ids)>1
                    and self.residency_layers is None
                    and len(self.caches) == len(pending[0].resident_block_ids)
                    and set(self.layer_groups.values()) == {0}):
                group=layer  # legacy one-layer-per-group fixture protocol
            mapping={}
            if snapshot is not None:
                if group>=snapshot.residency.shape[0]:raise ValueError('worker layer group out of range')
                for state in range(snapshot.host_block_ids.shape[0]):
                    for page,h in enumerate(snapshot.host_block_ids[state].tolist()):
                        block=int(snapshot.residency[group,state,page])
                        if h>=0 and block>0:
                            for i in range(self.block_size):
                                physical=block*self.block_size+i; slot=h*self.block_size+i
                                if physical in mapping and mapping[physical]!=slot:
                                    raise ValueError('runtime resident block has multiple owners')
                                mapping[physical]=slot
            commands=[]
            for t in pending:
                if group>=len(t.resident_block_ids):raise ValueError('transfer group count mismatch')
                block=t.resident_block_ids[group]
                ids=torch.arange(block*self.block_size,(block+1)*self.block_size)
                slots=torch.arange(t.host_block_id*self.block_size,(t.host_block_id+1)*self.block_size)
                desc=self.layers[name];desc.indices(ids)
                if block<=0 or t.host_block_id<0 or int(slots[-1])>=self.host_capacity*self.block_size:
                    raise ValueError('transfer page out of range')
                if t.restore and any(s not in self._valid_host[name] for s in slots.tolist()):
                    raise desc.error('restore requires explicitly initialized host rows')
                commands.append((t,ids,slots))
            if mapping or commands:required[name]=(mapping,commands)
        # Back up only touched rows; restore all layers if a later copy fails.
        backups=[];old_maps={n:dict(m) for n,m in self._row_maps.items()}
        old_valid={n:set(v) for n,v in self._valid_host.items()}
        copied=0
        gpu_to_cpu_bytes = cpu_to_gpu_bytes = 0
        try:
            if snapshot is not None:self._row_maps={name:{} for name in self.caches}
            for name,(mapping,commands) in required.items():
                desc=self.layers[name]
                if mapping:
                    ids=torch.tensor(list(mapping));slots=torch.tensor(list(mapping.values()))
                    host=self._host(name)
                    backups.append((host,slots,host.index_select(0,slots).clone()))
                    self.request_rows(name,ids,host_row_ids=slots)
                for t,ids,slots in commands:
                    host=self._host(name)
                    if t.restore:
                        backups.append((desc,ids,desc.read(ids)))
                        desc.write(ids,host.index_select(0,slots))
                    else:
                        backups.append((host,slots,host.index_select(0,slots).clone()))
                        self.request_rows(name,ids,host_row_ids=slots,refresh=True)
                    expected=host.index_select(0,slots)
                    if not torch.equal(desc.read(ids).view(torch.uint8),expected.view(torch.uint8)):
                        raise RuntimeError('transfer byte verification failed')
                    slot_set=set(slots.tolist()); row_set=set(ids.tolist())
                    self._row_maps[name]={r:h for r,h in self._row_maps[name].items() if h not in slot_set or r in row_set}
                    self._row_maps[name].update(zip(ids.tolist(),slots.tolist()))
                    copied+=len(ids)
                    nbytes = len(ids) * desc.width * desc.tensor.element_size()
                    if t.restore:
                        cpu_to_gpu_bytes += nbytes
                    else:
                        gpu_to_cpu_bytes += nbytes
                self._publish(name)
        except Exception:
            for target,ids,values in reversed(backups):
                if isinstance(target,LayerDescriptor):target.write(ids,values)
                else:target.index_copy_(0,ids,values)
            self._row_maps=old_maps
            self._valid_host=old_valid
            for name in self.host_views:self._publish(name)
            raise
        self._descriptors.update({t.transfer_id:t for t in pending})
        self._applied.update(t.transfer_id for t in pending)
        self._completed.update({t.transfer_id:1 for t in pending})
        self.copied_rows+=copied
        self.gpu_to_cpu_bytes += gpu_to_cpu_bytes
        self.cpu_to_gpu_bytes += cpu_to_gpu_bytes
        self.runtime_state=snapshot
        for name,context in self.contexts.items():
            context['host_source']=self.sources.get(name)
            context['residency_plan']=metadata

    def save_kv_layer(self,layer_name,kv_layer=None):
        if not residency_enabled() or layer_name not in self.caches:return
        registered=self.caches[layer_name]
        if kv_layer is not None and kv_layer is not registered:
            # MLA's bind_kv_cache removes the unit head dimension. Accept that
            # same strided typed view, while rejecting clones/transposes/slices.
            def geometry(t):return tuple((n,s) for n,s in zip(t.shape,t.stride()) if n!=1)
            if (not isinstance(kv_layer,torch.Tensor) or not isinstance(registered,torch.Tensor)
                    or kv_layer.data_ptr()!=registered.data_ptr() or kv_layer.dtype!=registered.dtype
                    or kv_layer.device!=registered.device or geometry(kv_layer)!=geometry(registered)):
                raise ValueError('save must reference its registered cache tensor or an equivalent unit-dimension view')
        ids=torch.tensor(list(self._row_maps[layer_name]),dtype=torch.int64)
        if ids.numel():self.request_rows(layer_name,ids)

    def close(self):
        for name,context in self.contexts.items():
            cache=self.caches[name]
            if layer_context(cache) is context:register_layer_context(cache,None)
        self.contexts.clear();self._descriptors.clear()
        super().close()
        self.layers.clear();self._valid_host.clear();self._paged_host_views.clear();self._host_offset=0
        self.reclaim_block_tables.clear()
        self.runtime_state=None

    def runtime_stats(self):
        stats = super().runtime_stats()
        if residency_enabled():
            stats.update(GPU_to_CPU_bytes=self.gpu_to_cpu_bytes,
                         CPU_to_GPU_bytes=self.cpu_to_gpu_bytes)
        return stats
