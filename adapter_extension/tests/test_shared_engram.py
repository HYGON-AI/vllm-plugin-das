"""Exercise in-process shared Engram tables without a GPU."""

import gc
import importlib.util
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


MODULE = Path(__file__).parents[1] / "src/hcu_vllm_das/models/hy_v4_flash/shared_engram.py"
spec = importlib.util.spec_from_file_location("shared_engram_under_test", MODULE)
shared = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shared
spec.loader.exec_module(shared)


class FakeGroup:
    def __init__(self, rank=0, world_size=1, path=None, error=None):
        self.rank_in_group = rank
        self.world_size = world_size
        self._path = path
        self._error = error

    def broadcast_object(self, payload):
        if self.world_size == 1:
            return payload
        return (self._path, self._error)

    def barrier(self):
        return None


def child_map(path, shape, queue):
    import mmap
    import numpy as np

    nbytes = shape[0] * shape[1] * 2
    rounded = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    with open(path, "r+b") as handle:
        inode = os.fstat(handle.fileno()).st_ino
        mapping = mmap.mmap(handle.fileno(), rounded, flags=mmap.MAP_SHARED)
    owner = np.frombuffer(mapping, dtype=np.uint8, count=nbytes)
    tensor = torch.from_numpy(owner).view(torch.bfloat16).view(shape)
    queue.put({"pid": os.getpid(), "data": tensor.float().tolist(), "inode": inode})
    del tensor, owner
    gc.collect()
    mapping.close()


class SharedEngramStorageTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.value = torch.arange(17 * 96, dtype=torch.float32).view(17, 96).to(torch.bfloat16)

    def tearDown(self):
        self.directory.cleanup()

    def test_leader_creates_one_mapping_and_publishes_rows(self):
        group = FakeGroup()
        tensor = shared.allocate_shared_table(
            tuple(self.value.shape), torch.bfloat16, group,
            shm_path=self.directory.name, register=False,
        )
        shared.publish_shared_table(tensor, self.value, group)
        self.assertTrue(torch.equal(tensor, self.value))
        mapping = tensor._hcu_flash_engram_mapping
        del tensor
        gc.collect()
        mapping.close()

    def test_independent_process_maps_the_same_file(self):
        group = FakeGroup()
        original = tempfile.NamedTemporaryFile

        def named_temp(*args, **kwargs):
            kwargs["delete"] = False
            return original(*args, **kwargs)

        with patch.object(shared.tempfile, "NamedTemporaryFile", named_temp):
            tensor = shared.allocate_shared_table(
                tuple(self.value.shape), torch.bfloat16, group,
                shm_path=self.directory.name, register=False,
            )
        shared.publish_shared_table(tensor, self.value, group)
        path = next(Path(self.directory.name).glob("hy4_engram_*"))
        inode = path.stat().st_ino
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        child = context.Process(target=child_map, args=(str(path), tuple(self.value.shape), queue))
        child.start()
        try:
            result = queue.get(timeout=30)
            child.join(timeout=30)
            self.assertEqual(child.exitcode, 0)
            self.assertNotEqual(result["pid"], os.getpid())
            self.assertEqual(result["inode"], inode)
            self.assertEqual(result["data"], self.value.float().tolist())
        finally:
            if child.is_alive():
                child.terminate()
                child.join(timeout=10)
            queue.close()
            queue.join_thread()
            mapping = tensor._hcu_flash_engram_mapping
            del tensor
            gc.collect()
            mapping.close()

    def test_registration_lives_until_last_storage_view(self):
        hip = Mock()
        hip.device_pointer.side_effect = lambda pointer: pointer
        runtime = SimpleNamespace(runtime=lambda: hip)
        group = FakeGroup()
        with patch.dict(sys.modules, {"hcu_vllm_das.engram_host": runtime}), \
                patch.object(torch.Tensor, "is_pinned", return_value=True), \
                patch.object(shared, "_CHUNK", 1024):
            tensor = shared.allocate_shared_table(
                tuple(self.value.shape), torch.bfloat16, group,
                shm_path=self.directory.name, register=True,
            )
            shared.publish_shared_table(tensor, self.value, group)
            view = tensor.view(-1)
            pointers = [call.args[0] for call in hip.register.call_args_list]
            self.assertGreaterEqual(len(pointers), 1)
            del tensor
            gc.collect()
            hip.unregister.assert_not_called()
            self.assertTrue(torch.equal(view.reshape_as(self.value), self.value))
            del view
            gc.collect()
            self.assertEqual(
                [call.args[0] for call in hip.unregister.call_args_list],
                list(reversed(pointers)),
            )

    def test_partial_registration_failure_unregisters_completed_ranges(self):
        hip = Mock()
        hip.register.side_effect = [None, RuntimeError("injected registration failure")]
        runtime = SimpleNamespace(runtime=lambda: hip)
        group = FakeGroup()
        with patch.dict(sys.modules, {"hcu_vllm_das.engram_host": runtime}), \
                patch.object(shared, "_CHUNK", 1024):
            with self.assertRaisesRegex(RuntimeError, "injected registration failure"):
                shared.allocate_shared_table(
                    tuple(self.value.shape), torch.bfloat16, group,
                    shm_path=self.directory.name, register=True,
                )
        pointer = hip.register.call_args_list[0].args[0]
        hip.unregister.assert_called_once_with(pointer)


class SharedEngramAdmissionTest(unittest.TestCase):
    def test_sharing_requires_cpu_offload_and_a_replica_group(self):
        config = SimpleNamespace(
            engram_config=SimpleNamespace(dp_shared_memory=True),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1, data_parallel_size=1
            ),
        )
        self.assertIsNone(shared.resolve_share_group(config, False))
        self.assertIsNone(shared.resolve_share_group(config, True))

        config.engram_config.dp_shared_memory = False
        config.parallel_config.prefill_context_parallel_size = 8
        self.assertIsNone(shared.resolve_share_group(config, True))


if __name__ == "__main__":
    unittest.main()
