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
from functools import partial

import httpx
import torch

from hcu_adapter.infra.kill_switch import op_disabled
from hcu_adapter.infra.native_namespace import bind_native
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as native,
)
from vllm.distributed.parallel_state import get_pcp_group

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
    parse_bootstrap_entry,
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


def _validate(config) -> bool:
    """Validate both roles and return whether this producer routes by request."""
    parallel = config.parallel_config
    transfer = config.kv_transfer_config
    request_sender = (
        parallel.prefill_context_parallel_size > 1
        and transfer.kv_role == 'kv_producer'
        and mooncake_pcp_request_sender_enabled()
    )
    if request_sender:
        if transfer.get_from_extra_config('bootstrap_server_address', None) is not None:
            raise ValueError(
                'PCP request routing does not support bootstrap_server_address; '
                'use the locally managed bootstrap server'
            )
        if layer_split_enabled(config):
            raise ValueError('PCP request routing cannot be combined with layer split')
    if is_standard_vl_target(config.model_config.hf_config):
        classify_standard_hy4_role(config)
    elif getattr(config.model_config.hf_config, 'model_type', None) != 'hy_v4':
        raise ValueError('HY4 PCP Mooncake requires the HY4 text model')
    elif parallel.prefill_context_parallel_size > 1:
        if any(getattr(parallel, name) != 1 for name in (
                'tensor_parallel_size', 'pipeline_parallel_size',
                'data_parallel_size', 'decode_context_parallel_size')):
            raise ValueError('HY4 PCP Mooncake producer requires TP1/PP1/DP1/DCP1')
        if transfer.kv_role != 'kv_producer':
            raise ValueError('HY4 PCP Mooncake supports a PCP producer and non-PCP consumer')
    return request_sender


def _sync_pcp_sender_config(config, group, engine_id):
    # A headless node may have generated its own engine ID. Core only syncs
    # TP/PP. Even disabled ranks must join before any listener can start.
    try:
        if group.world_size != config.parallel_config.prefill_context_parallel_size:
            raise ValueError('HY4 PCP Mooncake group size disagrees with configuration')
        local = (_validate(config), engine_id, None)
    except ValueError as exc:
        # A malformed switch must not leave the other ranks in the collective.
        local = (False, engine_id, str(exc))
    peers = [None] * group.world_size
    with torch.inference_mode(False):
        torch.distributed.all_gather_object(peers, local, group=group.cpu_group)
    enabled, primary_id, _ = peers[0]
    for rank, (flag, _, error) in enumerate(peers):
        if error:
            raise ValueError(f'Invalid Mooncake configuration on PCP rank {rank}: {error}')
        if flag != enabled:
            raise ValueError(
                'VLLM_HCU_MOONCAKE_PCP_REQUEST_SENDER differs across PCP ranks '
                f'(rank 0: {enabled}, rank {rank}: {flag})'
            )
    if enabled:
        engine_id = config.kv_transfer_config.engine_id = primary_id
    return enabled, engine_id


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
        self._pcp_request_sender = _validate(vllm_config)
        self._standard_dfly_replay = requires_last_prompt_replay(vllm_config)
        self._standard_dfly_sender = (
            is_standard_dfly_pd(vllm_config)
            and vllm_config.kv_transfer_config.kv_role == 'kv_producer'
        )
        super().__init__(vllm_config, engine_id, kv_cache_config)
        if ((self._standard_dfly_replay or self._standard_dfly_sender)
                and (self._has_mamba or self._bounded_replay)):
            raise ValueError('Standard VL DFly PD requires full attention KV without bounded replay')

    def on_new_request(self, request):
        params = request.kv_transfer_params
        if self._pcp_request_sender and params and params.get('do_remote_decode'):
            transfer_id = params.get('transfer_id')
            if not isinstance(transfer_id, str) or not transfer_id:
                # Disable the send before Core creates a placeholder or a KV lease.
                native.logger.warning('Skipping PCP send for %s: invalid transfer_id',
                                      request.request_id)
                request.kv_transfer_params = dict(params, do_remote_decode=False)
        return super().on_new_request(request)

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
        producer = vllm_config.kv_transfer_config.kv_role == 'kv_producer'
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_rank = 0
        if producer and self.pcp_size > 1:
            group = get_pcp_group()
            self._pcp_request_sender, engine_id = _sync_pcp_sender_config(
                vllm_config, group, engine_id
            )
            self.pcp_rank = int(group.rank_in_group)
            if self._pcp_request_sender:
                native.logger.info(
                    'Mooncake PCP request sender enabled: pcp_rank=%d/%d',
                    group.rank_in_group,
                    group.world_size,
                )
        else:
            self._pcp_request_sender = _validate(vllm_config)
        self._ready_sends_enabled = producer and is_standard_vl_target(
            vllm_config.model_config.hf_config
        )
        self._native_send_tasks = set()
        self._ready_send_slots = None
        self._pcp_receive_tasks = set()
        self._canonical_pcp_sender = self.pcp_rank == 0
        self._remote_pcp_senders = {}
        try:
            _init_native(self, vllm_config, engine_id, kv_cache_config)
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
        # Keep Core's timeout, retry budget and backoff. Only extend the payload.
        payload = partial(
            PcpRegisterWorkerPayload,
            pcp_rank=self.pcp_rank,
            pcp_size=self.pcp_size,
            tp_size=self.tp_size,
            pp_size=self.pp_size,
        )
        register = bind_native(native.MooncakeConnectorWorker.register_worker_with_bootstrap,
                               {'RegisterWorkerPayload': payload})
        return await register(self)

    async def _mooncake_sender_listener(self, ready_event):
        if not self._canonical_pcp_sender and not self._pcp_request_sender:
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
        # Validate before dispatch so Core's sender worker replies with ERROR
        # for a misrouted pull on both the direct and ready-send paths.
        if self._pcp_request_sender:
            for transfer_id, _ in meta.req_blocks.values():
                if pcp_sender_rank(transfer_id, self.pcp_size) != self.pcp_rank:
                    raise ValueError('Mooncake transfer was routed to the wrong PCP sender')
        if not getattr(self, '_ready_sends_enabled', False):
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

    def _fail_pull_metas(self, pull_metas, message, req_ids=None):
        # Core pops failed IDs. Preserve the caller's batch and return the survivors.
        remaining = dict(pull_metas)
        if req_ids is None:
            req_ids = pull_metas.keys()
        self._handle_failed_recv(remaining, req_ids, message)
        return remaining

    async def _connect_to_prefiller_bootstrap(self, remote_bootstrap_addr):
        """Discover producer workers, waiting briefly for all PCP registrations."""
        url = remote_bootstrap_addr + '/query'
        request_errors = 0
        async with httpx.AsyncClient(
            timeout=native.envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        ) as client:
            for attempt in range(1, _BOOTSTRAP_QUERY_ATTEMPTS + 1):
                try:
                    response = await client.get(url)
                except httpx.RequestError:
                    request_errors += 1
                    if (request_errors >= native._BOOTSTRAP_MAX_ATTEMPTS
                            or attempt == _BOOTSTRAP_QUERY_ATTEMPTS):
                        raise
                    await asyncio.sleep(0.1)
                    continue
                # Only a 503 means the PCP registry is still filling up.
                if response.status_code != 503 or attempt == _BOOTSTRAP_QUERY_ATTEMPTS:
                    response.raise_for_status()
                    break
                await asyncio.sleep(_BOOTSTRAP_QUERY_RETRY_SECONDS)

        # Validate the entire snapshot before publishing any peer.
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError('Mooncake bootstrap query must return a map')
        discovered = [parse_bootstrap_entry(entry) for entry in data.values()]
        for engine_id, workers, topology in discovered:
            self._remote_agents[engine_id] = workers
            self._tp_size[engine_id] = topology.tp_size if topology else len(workers)
            if topology:
                self._remote_pcp_senders[engine_id] = topology
            else:
                self._remote_pcp_senders.pop(engine_id, None)

    def _receive_kv_from_pcp_senders(self, remote_engine_id, pull_metas):
        topology = self._remote_pcp_senders[remote_engine_id]
        try:
            remote_tp_ranks = self.transfer_topo.handshake_target_ranks(
                self._tp_size[remote_engine_id]
            )
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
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
            try:
                return super().receive_kv(remote_engine_id, pull_metas)
            except (AssertionError, KeyError, TypeError, ValueError) as exc:
                # Core resolves all peer addresses before scheduling the pulls.
                self._fail_pull_metas(pull_metas, f'Mooncake route setup failed: {exc}')
                return
        self._receive_kv_from_pcp_senders(remote_engine_id, pull_metas)

    async def handle_new_engine_id(self, remote_engine_id, pull_metas):
        invalid = [
            req_id for req_id, meta in pull_metas.items()
            if not isinstance(meta.remote_bootstrap_addr, str)
            or not meta.remote_bootstrap_addr.strip()
        ]
        if invalid:
            pull_metas = self._fail_pull_metas(
                pull_metas, 'Invalid Mooncake bootstrap address', invalid
            )
        if not pull_metas:
            return
        remote_bootstrap_addr = next(iter(pull_metas.values())).remote_bootstrap_addr
        try:
            pending = self._pending_bootstrap_queries
            if remote_bootstrap_addr in pending:
                await pending[remote_bootstrap_addr].wait()
            else:
                pending[remote_bootstrap_addr] = asyncio.Event()
                try:
                    await self._connect_to_prefiller_bootstrap(remote_bootstrap_addr)
                finally:
                    pending.pop(remote_bootstrap_addr).set()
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
        if not self._pcp_request_sender and self._canonical_pcp_sender:
            return await super().record_send_reqs(metadata)

        # Only the owner waits for an ACK. Replicas report final blocks once
        # and need no state for placeholders or cancelled requests.
        owned = native.MooncakeConnectorMetadata() if self._pcp_request_sender else None
        for request_id, (transfer_id, blocks) in metadata.reqs_to_send.items():
            if owned is not None:
                try:
                    if pcp_sender_rank(transfer_id, self.pcp_size) == self.pcp_rank:
                        owned.reqs_to_send[request_id] = (transfer_id, blocks)
                        continue
                except ValueError as exc:
                    native.logger.error('Skipping PCP send for %s: %s', request_id, exc)
            if blocks:
                self.finished_sending_reqs.add(request_id)

        if owned is None:
            return
        if metadata.reqs_not_processed:
            # Core pops cancellations after inserting this batch's placeholders.
            # Aborts before allocation have no entry to pop on any rank.
            pending = {tid for tid, blocks in owned.reqs_to_send.values() if not blocks}
            owned.reqs_not_processed = {
                tid for tid in metadata.reqs_not_processed
                if isinstance(tid, str) and (tid in self.reqs_need_send or tid in pending)
            }
        await super().record_send_reqs(owned)


class MooncakeConnector(native.MooncakeConnector):
    # Retain Core's connector identifier so its configuration compatibility
    # guards (including auxiliary output exclusion) still recognize Mooncake.
    # The explicit external module path selects this class, not a registry edit.
    # Reuse the complete native constructor and transport, substituting this
    # worker class in a private namespace.
    _init_core = bind_native(native.MooncakeConnector.__init__,
                             {'MooncakeConnectorWorker': HY4PCPMooncakeWorker,
                              'MooncakeConnectorScheduler': HY4PCPMooncakeScheduler})

    def __init__(self, vllm_config, role, kv_cache_config):
        self._init_core(vllm_config, role, kv_cache_config)
        # Core cached the local ID before constructing the worker.
        self.engine_id = vllm_config.kv_transfer_config.engine_id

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
