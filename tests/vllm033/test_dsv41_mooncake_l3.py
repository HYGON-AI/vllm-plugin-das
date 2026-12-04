# SPDX-License-Identifier: Apache-2.0
import ctypes
import unittest
from concurrent.futures import Future
from types import SimpleNamespace

from hcu_vllm_das.dsv41.mooncake_l3 import (
    OwnerBuffers, PageComponent, PrefixLayout, SchedulerStore, WorkerStore,
)


class MemoryStore:
    def __init__(self):
        self.objects = {}

    def batch_is_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, replicate_config):
        for key, row, lengths in zip(keys, addresses, sizes):
            self.objects[key] = [ctypes.string_at(address, size)
                                 for address, size in zip(row, lengths)]
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        result = []
        for key, row, lengths in zip(keys, addresses, sizes):
            if key not in self.objects:
                result.append(-1)
                continue
            for address, data, size in zip(row, self.objects[key], lengths):
                ctypes.memmove(address, data, min(size, len(data)))
            result.append(sum(map(len, self.objects[key])))
        return result


def pcp4_replay_layout():
    components = [PageComponent(0, 64, rank, (f'main{rank}',)) for rank in range(4)]
    components += [
        PageComponent(1, 32, rank, (f'swa{rank}',), window_tokens=127,
                      bounded_replay=True, replay_write_window=128)
        for rank in range(4)
    ]
    return PrefixLayout('w4a8', 4, components, {})


def record_prefill(scheduler, request_id, stop, start=0):
    output = SimpleNamespace(
        preempted_req_ids=set(), finished_req_ids=set(),
        scheduled_new_reqs=[SimpleNamespace(req_id=request_id, num_computed_tokens=start, replay_start=0)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={request_id: stop - start},
    )
    scheduler.record_scheduled_forward(output)
    return output


class MooncakeL3Tests(unittest.TestCase):
    def setUp(self):
        self.components = (
            PageComponent(0, 64, 0, ('source0', 'indexer0')),
            PageComponent(0, 64, 4, ('source4',)),
            PageComponent(2, 128, 4, ('indexer4',)),
        )
        self.layout = PrefixLayout('w4a8', 8, self.components, {'indexer': 'fp4'})
        self.hashes = [bytes([i]) for i in range(1, 9)]

    def test_hit_requires_every_shard_and_cache_group(self):
        store = MemoryStore()
        pages = self.layout.pages(self.hashes, 32, 0, 256)
        store.objects = {page.key: [] for page in pages}
        self.assertEqual(self.layout.longest_hit(store, self.hashes, 32, 0, 256), (256, None))
        missing = next(page for page in pages if page.component.owner_rank == 4
                       and page.component.group_id == 0 and page.index == 3)
        del store.objects[missing.key]
        self.assertEqual(self.layout.longest_hit(store, self.hashes, 32, 0, 256), (128, None))
        self.assertEqual(self.layout.longest_hit(store, self.hashes, 32, 128, 256), (128, None))

    def test_malformed_lookup_is_a_miss(self):
        store = SimpleNamespace(batch_is_exist=lambda keys: [1])
        self.assertEqual(self.layout.longest_hit(store, self.hashes, 32, 0, 256), (0, None))

    def test_long_cold_prompt_only_probes_first_main_boundary(self):
        components = [
            PageComponent(0, 64, rank, (f'main{rank}',)) for rank in range(4)
        ] + [
            PageComponent(1, 32, rank, (f'swa{rank}',), window_tokens=127)
            for rank in range(4)
        ]
        layout = PrefixLayout('w4a8', 4, components, {})
        calls = []

        def miss(keys):
            calls.append(keys)
            return [0] * len(keys)

        hashes = [i.to_bytes(4, 'little') for i in range(4096)]
        self.assertEqual(layout.longest_hit(SimpleNamespace(batch_is_exist=miss),
                                            hashes, 32, 0, 131072), (0, None))
        first_main = [page.key for page in layout.pages(hashes, 32, 0, 64)
                      if not page.component.window_tokens]
        self.assertEqual(len(first_main), 4)
        self.assertEqual(calls, [first_main])

    def test_long_main_only_prefix_probes_one_window_page_per_mode_and_boundary(self):
        layout = pcp4_replay_layout()

        for boundary in (32768, 131072):
            with self.subTest(boundary=boundary):
                hashes = [i.to_bytes(4, 'little') for i in range(boundary // 32)]
                store = MemoryStore()
                scheduler = SchedulerStore(layout, 32, store)
                length = boundary + 1
                request = SimpleNamespace(request_id='writer', block_hashes=hashes,
                                          num_prompt_tokens=length, num_computed_tokens=length,
                                          skip_reading_prefix_cache=False)
                blocks = (list(range(1, boundary // 64 + 1)), list(range(1, boundary // 32 + 1)))
                record_prefill(scheduler, request.request_id, length)
                self.assertTrue(scheduler.save_finished(request, blocks, False))
                pages = scheduler.saves[request.request_id].pages
                self.assertEqual(len(pages), 4 * (boundary // 64))
                store.objects = {page.key: [] for page in pages}
                calls = []

                def probe(keys):
                    calls.append(keys)
                    return MemoryStore.batch_is_exist(store, keys)

                store.batch_is_exist = probe
                self.assertEqual(scheduler.lookup(request, 0), (0, False))
                self.assertEqual(len(calls[0]), 4)
                self.assertLessEqual(len(calls), 16)
                # Two window modes, plus a bounded number of main-page probes.
                self.assertLessEqual(sum(map(len, calls)), 24 + 2 * (boundary // 64))

    def test_long_prompt_probes_windows_only_up_to_the_shared_main_prefix(self):
        layout = pcp4_replay_layout()
        hashes = [i.to_bytes(4, 'little') for i in range(4096)]
        for shared_blocks, max_calls, max_keys in ((1, 3, 14), (64, 12, 160)):
            with self.subTest(shared_blocks=shared_blocks):
                store = MemoryStore()
                pages = layout.pages(hashes, 32, 0, 64 * shared_blocks, 'full')
                store.objects = {page.key: [] for page in pages if not page.component.window_tokens}
                calls = []

                def probe(keys):
                    calls.append(len(keys))
                    return MemoryStore.batch_is_exist(store, keys)

                store.batch_is_exist = probe
                self.assertEqual(layout.longest_hit(store, hashes, 32, 0, 131072), (0, None))
                self.assertLessEqual(len(calls), max_calls)
                self.assertLessEqual(sum(calls), max_keys)

                # A complete earlier window can still be loaded at the last
                # common boundary, including when a sparse main probe misses.
                store.objects.update({page.key: [] for page in pages})
                self.assertEqual(layout.longest_hit(store, hashes, 32, 0, 131072),
                                 (64 * shared_blocks, 'full'))

    def test_sliding_window_only_needs_the_live_tail_at_the_hit(self):
        window = PageComponent(1, 32, 6, ('swa',), window_tokens=95)
        layout = PrefixLayout('w4a8', 8, (*self.components, window), {})
        pages = layout.pages(self.hashes, 32, 0, 256)
        tail = [page for page in pages if page.component == window]
        self.assertEqual([page.index for page in tail], [5, 6, 7])
        store = MemoryStore()
        store.objects = {page.key: [] for page in pages}
        self.assertEqual(layout.longest_hit(store, self.hashes, 32, 0, 256), (256, None))
        del store.objects[tail[0].key]
        self.assertEqual(layout.longest_hit(store, self.hashes, 32, 0, 256), (0, None))

    def test_present_window_does_not_hide_a_gap_in_the_main_prefix(self):
        window = PageComponent(1, 32, 6, ('swa',), window_tokens=95,
                               bounded_replay=True, replay_write_window=96)
        layout = PrefixLayout('w4a8', 8, (*self.components, window), {})
        short = layout.pages(self.hashes, 32, 0, 128, 'trimmed')
        long = layout.pages(self.hashes, 32, 0, 256, 'full')
        store = MemoryStore()
        store.objects = {page.key: [] for page in short + long}
        missing = next(page for page in long if page.component.group_id == 0 and page.index == 2)
        del store.objects[missing.key]
        self.assertEqual(layout.longest_hit(store, self.hashes, 32, 0, 256), (128, 'trimmed'))

    def test_draft_window_is_written_once_and_restored_on_every_rank(self):
        component = PageComponent(0, 64, 0, ('draft',), window_tokens=63, replicated=True)
        layout = PrefixLayout('draft', 8, [component], {})
        pages = layout.pages(self.hashes, 32, 0, 64)
        src = ctypes.create_string_buffer(b'0000DATA0000')
        dst = ctypes.create_string_buffer(12)
        store = MemoryStore()

        def bind(rank, buf):
            return OwnerBuffers(rank, [SimpleNamespace(layer_name='draft',
                base_addr=ctypes.addressof(buf), block_len=4, kv_block_len=4)], {'draft': 3})

        self.assertTrue(bind(7, dst).save(store, pages, ([1],), None))
        self.assertFalse(store.objects)
        self.assertTrue(bind(0, src).save(store, pages, ([1],), None))
        self.assertTrue(bind(7, dst).load(store, pages, ([2],)))
        self.assertEqual(dst[8:12], b'DATA')

    def test_key_changes_with_namespace_or_layout(self):
        for namespace, indexer in (('other-weights', 'fp4'), ('w4a8', 'fp8')):
            changed = PrefixLayout(namespace, 8, self.components, {'indexer': indexer})
            self.assertNotEqual(self.layout.key_prefix, changed.key_prefix)
        reordered = PrefixLayout('w4a8', 8, reversed(self.components), {'indexer': 'fp4'})
        self.assertEqual(self.layout.key_prefix, reordered.key_prefix)

    def test_registers_shared_allocation_once_and_skips_other_ranks(self):
        storage = SimpleNamespace(data_ptr=lambda: 1000, nbytes=lambda: 256)
        tensor = SimpleNamespace(shape=(4,), untyped_storage=lambda: storage)
        caches = {'source0': tensor, 'indexer0': tensor}
        regions = [SimpleNamespace(layer_name=name) for name in (*caches, 'source4')]
        registered = []

        def register(address, size):
            registered.append((address, size))
            return 0

        store = SimpleNamespace(register_buffer=register)
        owner = OwnerBuffers.register(store, self.layout, 0, regions, caches)
        self.assertEqual(registered, [(1000, 256)])
        self.assertEqual(owner.block_counts, {'source0': 4, 'indexer0': 4})
        with self.assertRaisesRegex(ValueError, 'missing a persistent KV region'):
            OwnerBuffers.register(store, self.layout, 0, regions[1:], caches)
        self.assertEqual(registered, [(1000, 256)])

    def test_save_and_load_into_different_blocks_copy_only_owned_rows(self):
        source = ctypes.create_string_buffer(bytes(range(32)))
        target = ctypes.create_string_buffer(bytes(32))
        store = MemoryStore()
        pages = self.layout.pages(self.hashes, 32, 0, 128)

        def bind(buffer):
            base = ctypes.addressof(buffer)
            regions = [SimpleNamespace(layer_name=name, base_addr=base + offset,
                                       block_len=8, kv_block_len=3)
                       for name, offset in (('source0', 0), ('indexer0', 4))]
            return OwnerBuffers(0, regions, {'source0': 4, 'indexer0': 4})

        self.assertTrue(bind(source).save(store, pages, ([1, 2], [], []), None))
        self.assertEqual(len(store.objects), 2)
        self.assertTrue(bind(target).load(store, pages, ([3, 1], [], [])))
        expected = bytearray(32)
        expected[24:27], expected[28:31] = source[8:11], source[12:15]
        expected[8:11], expected[12:15] = source[16:19], source[20:23]
        self.assertEqual(target[:32], bytes(expected))
        store.objects[pages[0].key][0] = b'\x00'
        self.assertFalse(bind(target).load(store, pages, ([3, 1], [], [])))
        self.assertTrue(bind(source).save(store, pages, ([1, 2], [], []), None))
        # The second page disappears after lookup while the first still copies.
        del store.objects[pages[1].key]
        ctypes.memset(ctypes.addressof(target), 0, 32)
        self.assertFalse(bind(target).load(store, pages, ([3, 1], [], [])))
        self.assertEqual(target[24:32], bytes(expected[24:32]))
        self.assertEqual(target[8:16], bytes(8))
        with self.assertRaisesRegex(ValueError, 'null or out-of-range'):
            bind(target).load(store, pages, ([0, 1], [], []))

    def test_scheduler_uses_allocated_blocks_and_does_not_retry_failed_restore(self):
        store = MemoryStore()
        store.objects = {page.key: [] for page in self.layout.pages(self.hashes, 32, 0, 256)}
        scheduler = SchedulerStore(self.layout, 32, store)
        request = SimpleNamespace(request_id='req', block_hashes=self.hashes,
                                  num_prompt_tokens=257, num_computed_tokens=256,
                                  skip_reading_prefix_cache=False)
        self.assertEqual(scheduler.lookup(request, 128), (128, True))
        block_ids = ([1, 2, 7, 9], [], [3, 8])
        scheduler.load_after_alloc(request, SimpleNamespace(get_block_ids=lambda: block_ids), 128)
        self.assertTrue(scheduler.save_finished(request, block_ids, wait_for_pd=True))
        metadata = SimpleNamespace()
        scheduler.add_metadata(metadata)
        self.assertEqual(metadata.hcu_l3_loads['req'].block_ids, block_ids)
        self.assertEqual(len(metadata.hcu_l3_loads['req'].pages), 5)
        self.assertTrue(metadata.hcu_l3_saves['req'].wait_for_pd)
        self.assertFalse(scheduler.loads or scheduler.saves)
        scheduler.failed.add('req')
        self.assertEqual(scheduler.lookup(request, 0), (0, False))

    def test_aligned_prompt_can_reuse_the_last_page_without_a_compressor_ring(self):
        store = MemoryStore()
        pages = self.layout.pages(self.hashes, 32, 0, 256)
        store.objects = {page.key: [] for page in pages}
        scheduler = SchedulerStore(self.layout, 32, store)
        request = SimpleNamespace(request_id='same-prompt', block_hashes=self.hashes,
                                  num_prompt_tokens=256, skip_reading_prefix_cache=False)
        self.assertEqual(scheduler.lookup(request, 0), (255, True))
        scheduler.load_after_alloc(request, SimpleNamespace(get_block_ids=lambda: ()), 255)
        self.assertEqual(scheduler.loads[request.request_id].pages, pages)

    def test_blocks_remain_owned_until_both_store_and_pd_finish(self):
        worker = WorkerStore(SimpleNamespace(close=lambda: None), None, None)
        self.addCleanup(worker.close)
        put, get = Future(), Future()
        worker.loads['get'] = get
        worker.saves['put'] = (put, True)

        def collect(*sent):
            return worker.collect(SimpleNamespace(finished_sending=set(sent),
                                  finished_recving=set(), failed_recving=set()))

        self.assertFalse(collect('put').finished_sending)
        put.set_result(False)
        get.set_result(False)
        results = collect()
        self.assertEqual(results.finished_sending, {'put'})
        self.assertEqual(results.finished_recving, {'get'})
        self.assertEqual(results.failed_recving, {'get'})
        put = Future()
        worker.saves['put-before-pd'] = (put, True)
        put.set_result(True)
        self.assertFalse(collect().finished_sending)
        self.assertEqual(collect('put-before-pd').finished_sending, {'put-before-pd'})


if __name__ == '__main__':
    unittest.main()
