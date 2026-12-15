# SPDX-License-Identifier: Apache-2.0
"""PCP replica ownership for Core's direct Mooncake connector.

Select through kv_connector_module_path; the native connector stays unchanged.
Core PCP gathers complete MLA/indexer cache replicas. Only PCP rank zero may
publish a sender for the TP coordinate by default. With explicit request
routing, every PCP rank publishes a sender and owns a stable subset of transfer
IDs. All workers still report completion, so Core's world-size aggregator
retains KV until the real sender acknowledges.
"""
import asyncio

import httpx

from hcu_adapter.infra.kill_switch import op_disabled
from hcu_adapter.infra.native_namespace import bind_native
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as native,
)
from vllm.distributed.parallel_state import get_pcp_group
from vllm.utils.network_utils import make_zmq_path

from .environment import mooncake_pcp_request_sender_enabled
from .layer_split_config import layer_split_enabled
from .models.hy4_standard.pd_policy import (
    classify_standard_hy4_role,
    committed_remote_prompt_tokens,
    is_standard_dfly_pd,
    is_standard_vl_target,
    requires_last_prompt_replay,
)
from .pcp_request_sender import (
    PcpMooncakeBootstrapServer,
    PcpRegisterWorkerPayload,
    parse_pcp_sender_topology,
    pcp_sender_rank,
)


class _ReadySendAsyncio:
    def __init__(self, wait):
        self.wait = wait

    def __getattr__(self, name):
        return getattr(asyncio, name)


class _SenderListenerAsyncio:
    def __init__(self, gather):
        self.gather = gather

    def __getattr__(self, name):
        return getattr(asyncio, name)


def _validate(config):
    parallel = config.parallel_config
    transfer = config.kv_transfer_config
    if (parallel.prefill_context_parallel_size > 1
            and transfer.kv_role == 'kv_producer'
            and mooncake_pcp_request_sender_enabled()
            and transfer.get_from_extra_config('bootstrap_server_address', None)
            is not None):
        raise ValueError(
            'PCP request routing does not support bootstrap_server_address; '
            'use the locally managed bootstrap server'
        )
    if is_standard_vl_target(config.model_config.hf_config):
        classify_standard_hy4_role(config)
        return
    if getattr(config.model_config.hf_config, 'model_type', None) != 'hy_v4':
        raise ValueError('HY4 PCP Mooncake requires the HY4 text model')
    if parallel.prefill_context_parallel_size > 1:
        if any(getattr(parallel, name) != 1 for name in (
                'tensor_parallel_size', 'pipeline_parallel_size',
                'data_parallel_size', 'decode_context_parallel_size')):
            raise ValueError('HY4 PCP Mooncake producer requires TP1/PP1/DP1/DCP1')
        if config.kv_transfer_config.kv_role != 'kv_producer':
            raise ValueError('HY4 PCP Mooncake supports a PCP producer and non-PCP consumer')


_BOOTSTRAP_QUERY_ATTEMPTS = 30
_BOOTSTRAP_QUERY_RETRY_SECONDS = 1


class HY4PCPMooncakeScheduler(native.MooncakeConnectorScheduler):
    """Keep native leases/ACKs, replay the last real prompt token for DFly.

    The proxy discards P's sampled token and D receives the original prompt.
    KV alone does not reconstruct the target hidden state used to start DFly:
    commit only N-1 prompt tokens and let D execute token N itself. P still
    computes the complete original prompt; no Mamba-style request truncation
    or synthetic hidden state is involved.
    """

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        _validate(vllm_config)
        self._standard_dfly_replay = requires_last_prompt_replay(vllm_config)
        self._standard_dfly_sender = (
            is_standard_dfly_pd(vllm_config)
            and vllm_config.kv_transfer_config.kv_role == 'kv_producer'
        )
        super().__init__(vllm_config, engine_id, kv_cache_config)
        if ((self._standard_dfly_replay or self._standard_dfly_sender)
                and (self._has_mamba or self._bounded_replay)):
            raise ValueError('Standard VL DFly PD requires full attention KV without bounded replay')

    def _get_remote_prefill_token_count(self, num_prompt_tokens):
        if self._standard_dfly_replay:
            return committed_remote_prompt_tokens(num_prompt_tokens)
        return super()._get_remote_prefill_token_count(num_prompt_tokens)

    def request_finished(self, request, block_ids):
        result = super().request_finished(request, block_ids)
        if self._standard_dfly_sender and self.is_kv_producer and result[0]:
            pending_request, groups = self._reqs_need_send[request.request_id]
            committed = committed_remote_prompt_tokens(request.num_prompt_tokens)
            count = (committed + self.block_size - 1) // self.block_size
            if any(len(group) > count for group in groups):
                # P computed all N tokens, but D replays token N. When N-1
                # ends a block, exclude P's extra tail before Core selects a
                # source suffix for an actual partial prefix hit on D.
                # Keep the groups (including [[]] for N=1) and native lease:
                # the nonempty outer list is Core's completed-send marker.
                self._reqs_need_send[request.request_id] = (
                    pending_request, [group[:count] for group in groups]
                )
        return result


def _should_launch_bootstrap_server(config):
    if not native.should_launch_bootstrap_server(config):
        return False
    return (config.parallel_config.prefill_context_parallel_size == 1
            or get_pcp_group().rank_in_group == 0)


def _init_native(worker, config, engine_id, cache_config):
    # Bootstrap starts in Core's constructor, before the sender listener.
    # Keep its full body and all TP/PP/DP/external-bootstrap ownership rules.
    bindings = {'should_launch_bootstrap_server': _should_launch_bootstrap_server}
    if getattr(worker, '_pcp_request_sender', False):
        bindings['MooncakeBootstrapServer'] = PcpMooncakeBootstrapServer
    initialize = bind_native(native.MooncakeConnectorWorker.__init__, bindings)
    initialize(worker, config, engine_id, cache_config)


class HY4PCPMooncakeWorker(native.MooncakeConnectorWorker):
    async def _build_transfer_params(self, ready_reqs, agent_meta,
                                     local_regions, remote_regions):
        build = native.MooncakeConnectorWorker._build_transfer_params
        if op_disabled('hy4_mooncake_grouping_reuse'):
            return await build(self, ready_reqs, agent_meta, local_regions, remote_regions)

        # Core copies per-region block lists. Cache by their complete values,
        # not object identity, so packed/shared groups retain their semantics.
        # This cache is invocation-local: later prefix hits or KV allocations
        # must never reuse an earlier request's transfer plan.
        grouped = {}
        group = native.group_concurrent_contiguous

        def reuse(source, destination):
            key = (tuple(source), tuple(destination))
            result = grouped.get(key)
            if result is None:
                result = group(source, destination)
                grouped[key] = result
            return result

        build = bind_native(build, {'group_concurrent_contiguous': reuse})
        return await build(self, ready_reqs, agent_meta, local_regions, remote_regions)

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        self._native_entered = False
        _validate(vllm_config)
        self._ready_sends_enabled = (
            is_standard_vl_target(vllm_config.model_config.hf_config)
            and classify_standard_hy4_role(vllm_config) == 'producer'
        )
        self._native_send_tasks = set()
        self._ready_send_slots = None
        parallel = vllm_config.parallel_config
        self._canonical_pcp_sender = True
        self._pcp_request_sender = False
        self.pcp_size = int(
            getattr(parallel, 'prefill_context_parallel_size', 1) or 1
        )
        self.pcp_rank = 0
        self._replica_pending = {}
        self._pcp_receive_tasks = set()
        if self.pcp_size > 1:
            group = get_pcp_group()
            if group.world_size != self.pcp_size:
                raise ValueError('HY4 PCP Mooncake group size disagrees with configuration')
            self.pcp_rank = int(group.rank_in_group)
            self._canonical_pcp_sender = group.rank_in_group == 0
            self._pcp_request_sender = (
                getattr(vllm_config.kv_transfer_config, 'kv_role', None)
                == 'kv_producer'
                and mooncake_pcp_request_sender_enabled()
            )
            if self._pcp_request_sender:
                if getattr(parallel, 'pipeline_parallel_size', 1) != 1:
                    raise ValueError(
                        'PCP request routing requires pipeline_parallel_size=1'
                    )
                if getattr(parallel, 'data_parallel_size', 1) != 1:
                    raise ValueError(
                        'PCP request routing requires data_parallel_size=1'
                    )
                if getattr(parallel, 'decode_context_parallel_size', 1) != 1:
                    raise ValueError(
                        'PCP request routing requires decode_context_parallel_size=1'
                    )
                if layer_split_enabled(vllm_config):
                    raise ValueError(
                        'PCP request routing cannot be combined with layer split'
                    )
                native.logger.info(
                    'Mooncake PCP request sender enabled: pcp_rank=%d/%d',
                    group.rank_in_group,
                    group.world_size,
                )
        self._remote_pcp_senders = {}
        try:
            _init_native(self, vllm_config, engine_id, kv_cache_config)
            # Core marks every nonzero PCP producer as a dummy sender when
            # the cache is replicated.  That is correct for the default
            # rank-0-only path, but request routing gives each PCP rank real
            # ownership of a subset of transfer IDs.  Clear the native marker
            # after construction so the owner path reaches Mooncake's actual
            # ready/send state machine on every rank.
            if self._pcp_request_sender:
                self._pcp_dummy_sender = False
        except BaseException:
            self._cleanup_partial_init()
            raise
        self._native_entered = True

    def _cleanup_partial_init(self):
        # Core shutdown assumes its constructor reached async_zmq_ctx. A bind
        # or transport error may occur after threads started but before that.
        actions = []
        context = getattr(self, 'async_zmq_ctx', None)
        if context is not None:
            actions.append(context.term)
        executor = getattr(self, '_sender_executor', None)
        if executor is not None:
            actions.append(lambda: executor.shutdown(wait=False))
        for loop_name, thread_name in (('sender_loop', '_sender_listener_t'),
                                       ('receiver_loop', '_mooncake_receiver_t')):
            loop = getattr(self, loop_name, None)
            thread = getattr(self, thread_name, None)
            if loop is not None:
                # Queue the stop even when the new thread has not entered
                # run_forever yet; checking is_running alone races its start.
                actions.append(lambda loop=loop: loop.call_soon_threadsafe(loop.stop))
            if thread is not None:
                actions.append(lambda thread=thread: thread.join(timeout=5))
        bootstrap = getattr(self, 'bootstrap_server', None)
        if bootstrap is not None:
            actions.append(bootstrap.shutdown)
        for action in actions:
            try:
                action()
            except Exception:
                native.logger.exception('HY4 PCP Mooncake partial initialization cleanup failed')

    def __del__(self):
        # Validation may reject before Core creates any engine resources.
        if getattr(self, '_native_entered', False):
            super().__del__()

    async def register_worker_with_bootstrap(self):
        if not self._pcp_request_sender:
            return await super().register_worker_with_bootstrap()
        host, port = native.get_mooncake_bootstrap_addr(self.vllm_config)
        url = make_zmq_path('http', host, port) + '/register'
        worker_addr = make_zmq_path('tcp', self.hostname, self.side_channel_port)
        payload = PcpRegisterWorkerPayload(
            engine_id=self.engine_id,
            dp_rank=self.dp_rank,
            tp_rank=self.tp_rank,
            pp_rank=self.pp_rank,
            addr=worker_addr,
            pcp_rank=get_pcp_group().rank_in_group,
            pcp_size=self.pcp_size,
            tp_size=self.tp_size,
            pp_size=self.pp_size,
        )
        while True:
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(url, json=payload.model_dump())
                    response.raise_for_status()
                native.logger.debug(
                    'Registered Mooncake PCP sender rank %d/%d at %s',
                    payload.pcp_rank,
                    payload.pcp_size,
                    url,
                )
                return
            except httpx.ConnectError:
                await asyncio.sleep(1)
            except Exception:
                native.logger.exception(
                    'Failed to register Mooncake PCP sender at %s', url
                )
                raise

    async def _mooncake_sender_listener(self, ready_event):
        if not (
            self._canonical_pcp_sender
            or getattr(self, '_pcp_request_sender', False)
        ):
            ready_event.set()
            return
        if not getattr(self, '_ready_sends_enabled', False):
            return await super()._mooncake_sender_listener(ready_event)
        self._ready_send_slots = asyncio.Semaphore(self.num_sender_tasks)

        async def gather_dispatchers(*tasks, **kwargs):
            try:
                return await asyncio.gather(*tasks, **kwargs)
            finally:
                # Core closes the socket immediately after this gather. Drain
                # sends first: close unblocks Context.term(), whose shutdown
                # thread can then stop the sender loop without another turn.
                await self._cancel_native_send_tasks()

        listen = bind_native(native.MooncakeConnectorWorker._mooncake_sender_listener,
                             {'asyncio': _SenderListenerAsyncio(gather_dispatchers)})
        try:
            return await listen(self, ready_event)
        finally:
            # Also cover errors/cancellation before Core reaches its gather.
            await self._cancel_native_send_tasks()

    async def _cancel_native_send_tasks(self):
        tasks = tuple(self._native_send_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def send_kv_to_decode(self, identity, sock, meta):
        if not getattr(self, '_ready_sends_enabled', False):
            if getattr(self, '_pcp_request_sender', False):
                try:
                    for transfer_id, _ in getattr(meta, 'req_blocks', {}).values():
                        if pcp_sender_rank(transfer_id, self.pcp_size) != self.pcp_rank:
                            raise ValueError(
                                'Mooncake transfer was routed to the wrong PCP sender'
                            )
                except ValueError as error:
                    native.logger.error('%s', error)
                    response = native.MooncakeXferResponse(
                        status=native.MooncakeXferResponseStatus.ERROR,
                        err_msg=str(error),
                    )
                    await sock.send_multipart((identity, self._encoder.encode(response)))
                    return
            return await super().send_kv_to_decode(identity, sock, meta)
        if self._ready_send_slots is None:
            raise RuntimeError('HY4 producer ready-send listener is not initialized')
        # A pending prompt must not occupy a finite sender dispatcher: it can
        # otherwise hide a later ready prompt whose KV blocks P needs to free.
        task = asyncio.create_task(self._send_when_ready(identity, sock, meta))
        self._native_send_tasks.add(task)
        task.add_done_callback(self._native_send_tasks.discard)

    async def _send_when_ready(self, identity, sock, meta):
        held = False
        waiters = set()

        async def wait_ready(tasks, *args, **kwargs):
            nonlocal held
            if held:
                self._ready_send_slots.release()
                held = False
            waiters.update(tasks)
            done, pending = await asyncio.wait(tasks, *args, **kwargs)
            waiters.difference_update(done)
            if done:
                await self._ready_send_slots.acquire()
                held = True
            return done, pending

        send = bind_native(native.MooncakeConnectorWorker.send_kv_to_decode,
                           {'asyncio': _ReadySendAsyncio(wait_ready)})
        try:
            if getattr(self, '_pcp_request_sender', False):
                for transfer_id, _ in getattr(meta, 'req_blocks', {}).values():
                    if pcp_sender_rank(transfer_id, self.pcp_size) != self.pcp_rank:
                        raise ValueError(
                            'Mooncake transfer was routed to the wrong PCP sender'
                        )
            # Keep Core's validation, partial responses, timeout and ACK logic.
            # Bound ready work by the original task count; the native thread
            # pool still bounds actual transfers by num_sender_workers.
            await send(self, identity, sock, meta)
        except Exception as error:  # noqa: BLE001 - match Core's wire-error boundary
            native.logger.error('Error processing HY4 Mooncake xfer request: %s', error)
            response = native.MooncakeXferResponse(
                status=native.MooncakeXferResponseStatus.ERROR, err_msg=str(error))
            try:
                await sock.send_multipart((identity, self._encoder.encode(response)))
            except Exception:  # noqa: BLE001 - the reply channel may be closing
                native.logger.exception('Could not return HY4 Mooncake xfer error')
        finally:
            if held:
                self._ready_send_slots.release()
            for task in waiters:
                task.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    def _fail_pull_metas(self, pull_metas, message):
        # Core marks failures, queues HMA request errors or invalid blocks,
        # and waits for every peer before completing a receive. Preserve the
        # caller's batch: Core removes settled IDs from its per-peer mapping.
        self._handle_failed_recv(dict(pull_metas), list(pull_metas), message)

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr):
        """Discover producer workers, waiting briefly for all PCP registrations."""
        url = remote_bootstrap_addr + '/query'
        error = None
        try:
            for attempt in range(_BOOTSTRAP_QUERY_ATTEMPTS):
                try:
                    async with httpx.AsyncClient() as client:
                        response = await client.get(url)
                    if response.status_code == 503:
                        error = RuntimeError(response.text)
                        if attempt + 1 < _BOOTSTRAP_QUERY_ATTEMPTS:
                            await asyncio.sleep(_BOOTSTRAP_QUERY_RETRY_SECONDS)
                            continue
                    response.raise_for_status()
                    data = response.json()
                    if not isinstance(data, dict):
                        raise ValueError('Mooncake bootstrap query must return a map')
                    discovered = []
                    for dp_entry in data.values():
                        if not isinstance(dp_entry, dict):
                            raise ValueError('Mooncake bootstrap entry must be a map')
                        remote_engine_id = dp_entry['engine_id']
                        topology = parse_pcp_sender_topology(dp_entry)
                        if topology is None:
                            raw_workers = dp_entry['worker_addr']
                            worker_addr = {
                                int(tp_rank): {
                                    int(pp_rank): addr
                                    for pp_rank, addr in tp_entry.items()
                                }
                                for tp_rank, tp_entry in raw_workers.items()
                            }
                            remote_pcp_size = int(
                                dp_entry.get('pcp_size', 1) or 1
                            )
                            remote_layer_split = bool(
                                dp_entry.get('enable_dsa_cache_layer_split', False)
                            )
                            validate = getattr(
                                native, '_validate_bootstrap_worker_topology', None
                            )
                            if validate is not None:
                                validate(
                                    worker_addr,
                                    remote_pcp_size,
                                    remote_layer_split,
                                )
                            num_virtual = len(worker_addr)
                            remote_tp_size = (
                                num_virtual // remote_pcp_size
                                if remote_layer_split
                                else num_virtual
                            )
                            discovered.append((
                                remote_engine_id,
                                worker_addr,
                                None,
                                remote_tp_size,
                                (remote_pcp_size, remote_layer_split),
                            ))
                        else:
                            discovered.append((
                                remote_engine_id,
                                topology.worker_addr,
                                topology,
                                topology.tp_size,
                                None,
                            ))
                    remote_pcp_info = getattr(self, '_remote_pcp_info', None)
                    if remote_pcp_info is None:
                        remote_pcp_info = self._remote_pcp_info = {}
                    for (remote_engine_id, worker_addr, topology, tp_size,
                         native_pcp_info) in discovered:
                        self._remote_agents[remote_engine_id] = worker_addr
                        self._tp_size[remote_engine_id] = tp_size
                        if topology is not None:
                            self._remote_pcp_senders[remote_engine_id] = topology
                            self._remote_pcp_info.pop(remote_engine_id, None)
                        else:
                            self._remote_pcp_senders.pop(remote_engine_id, None)
                            if native_pcp_info is not None:
                                self._remote_pcp_info[remote_engine_id] = native_pcp_info
                    error = None
                    break
                except (httpx.ConnectError, httpx.TimeoutException) as exc:
                    error = exc
                except httpx.HTTPStatusError as exc:
                    error = exc
                    if exc.response.status_code != 503:
                        break
                except (KeyError, TypeError, ValueError) as exc:
                    error = exc
                    break
                if attempt + 1 < _BOOTSTRAP_QUERY_ATTEMPTS:
                    await asyncio.sleep(_BOOTSTRAP_QUERY_RETRY_SECONDS)
            if error is not None:
                native.logger.error(
                    'Failed to connect to bootstrap server %s after %d attempts: %s',
                    remote_bootstrap_addr, _BOOTSTRAP_QUERY_ATTEMPTS, error,
                )
        finally:
            pending = self._pending_bootstrap_queries.get(remote_bootstrap_addr)
            if pending is not None:
                pending.set()
                self._pending_bootstrap_queries.pop(remote_bootstrap_addr, None)

    def _receive_kv_from_pcp_senders(self, remote_engine_id, pull_metas):
        topology = self._remote_pcp_senders[remote_engine_id]
        try:
            remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
                self._tp_size[remote_engine_id]
            )
        except (KeyError, TypeError, ValueError) as exc:
            # A TP/topology mismatch happens before a ZMQ task is created;
            # route setup must complete the requests just like an address or
            # transfer-id validation failure, otherwise Core waits forever.
            self._fail_pull_metas(pull_metas, str(exc))
            return
        groups = {}
        for req_id, pull_meta in pull_metas.items():
            try:
                sender_rank = pcp_sender_rank(
                    pull_meta.transfer_id, topology.pcp_size
                )
            except ValueError as exc:
                self._fail_pull_metas({req_id: pull_meta}, str(exc))
                continue
            groups.setdefault(sender_rank, {})[req_id] = pull_meta

        for sender_rank, group in groups.items():
            try:
                worker_addrs = topology.worker_addrs(
                    sender_rank,
                    remote_tp_ranks,
                    self.pp_rank,
                    self.pp_size,
                )
            except (KeyError, TypeError, ValueError) as exc:
                self._fail_pull_metas(group, str(exc))
                continue
            for pull_meta in group.values():
                pull_meta.pull_tasks_count = len(worker_addrs)
            native.logger.debug(
                'Mooncake requests %s use PCP sender %d for engine %s, sources=%s',
                list(group), sender_rank, remote_engine_id, worker_addrs,
            )
            for worker_addr in worker_addrs:
                task = asyncio.create_task(
                    self.receive_kv_from_single_worker(worker_addr, group)
                )
                self._pcp_receive_tasks.add(task)
                task.add_done_callback(self._pcp_receive_tasks.discard)

    def receive_kv(self, remote_engine_id, pull_metas):
        topology = self._remote_pcp_senders.get(remote_engine_id)
        if topology is None:
            return super().receive_kv(remote_engine_id, pull_metas)
        self._receive_kv_from_pcp_senders(remote_engine_id, pull_metas)

    async def handle_new_engine_id(self, remote_engine_id, pull_metas):
        if not pull_metas:
            return
        remote_bootstrap_addr = next(iter(pull_metas.values())).remote_bootstrap_addr
        try:
            if remote_bootstrap_addr not in self._pending_bootstrap_queries:
                self._pending_bootstrap_queries[remote_bootstrap_addr] = asyncio.Event()
                await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
            else:
                await self._pending_bootstrap_queries[remote_bootstrap_addr].wait()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - finish malformed discovery
            self._fail_pull_metas(
                pull_metas,
                f'bootstrap discovery failed at {remote_bootstrap_addr}: {exc}',
            )
            return

        if remote_engine_id not in self._remote_agents:
            self._fail_pull_metas(
                pull_metas,
                f'engine_id {remote_engine_id} not found at {remote_bootstrap_addr}',
            )
            return
        self.receive_kv(remote_engine_id, pull_metas)

    async def record_send_reqs(self, metadata):
        request_sender = getattr(self, '_pcp_request_sender', False)
        if not request_sender and self._canonical_pcp_sender:
            return await super().record_send_reqs(metadata)

        if not request_sender:
            for request_id, (transfer_id, blocks) in metadata.reqs_to_send.items():
                if blocks:
                    self._replica_pending.pop(transfer_id, None)
                    self.finished_sending_reqs.add(request_id)
                else:
                    self._replica_pending[transfer_id] = request_id
            for transfer_id in metadata.reqs_not_processed:
                self._replica_pending.pop(transfer_id, None)
            return

        # The native state machine must see only requests owned by this PCP
        # rank.  A shallow metadata copy avoids mutating the scheduler-owned
        # object while retaining native cancellation/ACK handling.
        owner_metadata = type(metadata)()
        owner_metadata.reqs_to_send = {}
        owner_metadata.reqs_not_processed = set()
        pcp_rank = get_pcp_group().rank_in_group
        for request_id, (transfer_id, blocks) in metadata.reqs_to_send.items():
            owner = pcp_sender_rank(transfer_id, self.pcp_size)
            if owner != pcp_rank:
                if blocks:
                    self._replica_pending.pop(transfer_id, None)
                    self.finished_sending_reqs.add(request_id)
                else:
                    self._replica_pending[transfer_id] = request_id
                continue
            owner_metadata.reqs_to_send[request_id] = (transfer_id, blocks)

        for transfer_id in metadata.reqs_not_processed:
            # Native request_finished already frees aborted requests. Matching
            # its cancellation path must not emit a replica-only completion.
            if pcp_sender_rank(transfer_id, self.pcp_size) == pcp_rank:
                owner_metadata.reqs_not_processed.add(transfer_id)
            else:
                self._replica_pending.pop(transfer_id, None)
        await super().record_send_reqs(owner_metadata)


class MooncakeConnector(native.MooncakeConnector):
    # Retain Core's connector identifier so its configuration compatibility
    # guards (including auxiliary output exclusion) still recognize Mooncake.
    # The explicit external module path selects this class, not a registry edit.
    # Reuse the complete native constructor and transport, substituting this
    # worker class in a private namespace.
    __init__ = bind_native(native.MooncakeConnector.__init__,
                          {'MooncakeConnectorWorker': HY4PCPMooncakeWorker,
                           'MooncakeConnectorScheduler': HY4PCPMooncakeScheduler})

    def bind_connector_metadata(self, connector_metadata):
        self._early_send_metadata = None
        super().bind_connector_metadata(connector_metadata)
        worker = self.connector_worker
        if worker is not None and worker.is_kv_producer and not worker.is_kv_consumer:
            # MRV2 defers async start_load_kv until post_forward. On P this
            # would hold the previous completed requests' ready notifications
            # behind another long prefill. Submit those notifications at bind;
            # the native worker still owns transfer, ACK and block lifetime.
            worker.start_load_kv(connector_metadata)
            self._early_send_metadata = connector_metadata

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._connector_metadata
        if metadata is not None and metadata is getattr(self, '_early_send_metadata', None):
            return
        return super().start_load_kv(forward_context, **kwargs)

    def clear_connector_metadata(self):
        super().clear_connector_metadata()
        self._early_send_metadata = None
