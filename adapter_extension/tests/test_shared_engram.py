"""Exercise real local FD sharing and checkpoint admission without a GPU."""

import gc
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


MODULE = Path(__file__).parents[1] / "src/hcu_vllm_das/models/hy_v4_flash/shared_engram.py"
spec = importlib.util.spec_from_file_location("shared_engram_under_test", MODULE)
shared = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shared
spec.loader.exec_module(shared)


def child_read(socket_path, run_id, checkpoint_id, queue):
    s = shared.SharedEngramSpec(socket_path, run_id, checkpoint_id)
    tensor, mapping, owner, reply = shared.receive_table(s, 2, (17, 96))
    queue.put({"inode": reply["inode"], "data": tensor.float().tolist(), "pid": os.getpid()})
    del tensor, owner
    gc.collect()
    mapping.close()


class SharedEngramTransportTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.spec = shared.SharedEngramSpec(self.directory.name + "/owner.sock", secrets.token_hex(16), "0" * 64)
        self.value = torch.arange(17 * 96, dtype=torch.float32).view(17, 96).to(torch.bfloat16)
        self.owner = shared.SharedEngramOwner(self.spec)
        self.owner.add_table(2, self.value)
        self.owner.listen()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.serve)
        self.thread.start()

    def serve(self):
        while not self.stop.is_set():
            self.owner.serve_once()

    def tearDown(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.assertFalse(self.thread.is_alive())
        self.owner.close()
        self.directory.cleanup()

    def test_independent_process_receives_same_backing(self):
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        child = context.Process(target=child_read, args=(self.spec.socket_path, self.spec.run_id,
                                                        self.spec.checkpoint_id, queue))
        child.start()
        try:
            result = queue.get(timeout=30)
            child.join(timeout=30)
            self.assertEqual(child.exitcode, 0)
            self.assertNotEqual(result["pid"], os.getpid())
            self.assertEqual(result["inode"], os.fstat(self.owner.tables[2][0]).st_ino)
            self.assertEqual(result["data"], self.value.float().tolist())
        finally:
            if child.is_alive():
                child.terminate()
                child.join(timeout=10)
            queue.close()
            queue.join_thread()

    def test_client_mapping_outlives_owner(self):
        tensor, mapping, owner, _ = shared.receive_table(self.spec, 2, (17, 96))
        try:
            self.stop.set()
            self.thread.join(timeout=5)
            self.owner.close()
            self.assertTrue(torch.equal(tensor, self.value))
            self.assertFalse(Path(self.spec.socket_path).exists())
        finally:
            del tensor, owner
            gc.collect()
            mapping.close()

    def test_rejects_wrong_run_checkpoint_shape_or_layer_without_fd_leak(self):
        before = len(list(Path("/proc/self/fd").iterdir()))
        wrong_run = shared.SharedEngramSpec(self.spec.socket_path, "1" * 32, self.spec.checkpoint_id)
        wrong_checkpoint = shared.SharedEngramSpec(self.spec.socket_path, self.spec.run_id, "1" * 64)
        for request, layer, shape in ((wrong_run, 2, (17, 96)), (wrong_checkpoint, 2, (17, 96)),
                                      (self.spec, 3, (17, 96)), (self.spec, 2, (18, 96))):
            with self.subTest(layer=layer, shape=shape, request=request):
                with self.assertRaises(ValueError):
                    shared.receive_table(request, layer, shape)
        self.assertEqual(len(list(Path("/proc/self/fd").iterdir())), before)

    def test_published_tables_cannot_be_replaced(self):
        with self.assertRaises(ValueError):
            self.owner.add_table(2, self.value)

    def test_registration_lives_until_last_storage_view(self):
        hip = Mock()
        hip.device_pointer.side_effect = lambda pointer: pointer
        runtime = SimpleNamespace(runtime=lambda: hip)
        with patch.dict(sys.modules, {'hcu_vllm_das.engram_host': runtime}), \
                patch.object(torch.Tensor, 'is_pinned', return_value=True), \
                patch.object(shared, '_CHUNK', 1024):
            tensor = shared.attach_registered(self.spec, 2, self.value)
            view = tensor.view(-1)
            pointers = [call.args[0] for call in hip.register.call_args_list]
            self.assertEqual(len(pointers), 4)
            del tensor
            gc.collect()
            hip.unregister.assert_not_called()
            self.assertTrue(torch.equal(view.reshape_as(self.value), self.value))
            del view
            gc.collect()
            self.assertEqual([call.args[0] for call in hip.unregister.call_args_list],
                             list(reversed(pointers)))

    def test_partial_registration_failure_unregisters_completed_ranges(self):
        hip = Mock()
        hip.register.side_effect = [None, RuntimeError('injected registration failure')]
        runtime = SimpleNamespace(runtime=lambda: hip)
        with patch.dict(sys.modules, {'hcu_vllm_das.engram_host': runtime}), \
                patch.object(shared, '_CHUNK', 1024):
            with self.assertRaisesRegex(RuntimeError, 'injected registration failure'):
                shared.attach_registered(self.spec, 2, self.value)
        pointer = hip.register.call_args_list[0].args[0]
        hip.unregister.assert_called_once_with(pointer)

    def test_wrong_table_content_is_rejected_before_registration(self):
        hip = Mock()
        runtime = SimpleNamespace(runtime=lambda: hip)
        with patch.dict(sys.modules, {'hcu_vllm_das.engram_host': runtime}):
            with self.assertRaisesRegex(ValueError, 'samples differ'):
                shared.attach_registered(self.spec, 2, self.value + 1)
        hip.register.assert_not_called()
        hip.unregister.assert_not_called()


class SharedEngramCheckpointTest(unittest.TestCase):
    def test_opt_in_and_rejection_of_unsupported_load_paths(self):
        self.assertIsNone(shared.configured_spec(SimpleNamespace(additional_config=None), False))
        option = {'socket': '/private/owner.sock', 'run_id': '0' * 32}
        config = SimpleNamespace(additional_config={'hyv4_flash_engram_shared': option},
                                 parallel_config=SimpleNamespace(tensor_parallel_size=1),
                                 load_config=SimpleNamespace(load_format='auto'))
        with self.assertRaisesRegex(ValueError, 'CPU offload'):
            shared.configured_spec(config, False)
        config.parallel_config.tensor_parallel_size = 2
        with self.assertRaisesRegex(ValueError, 'TP1'):
            shared.configured_spec(config, True)
        config.parallel_config.tensor_parallel_size = 1
        config.load_config.load_format = 'dummy'
        with self.assertRaisesRegex(ValueError, 'real local safetensors'):
            shared.configured_spec(config, True)
        config.additional_config['hyv4_flash_engram_shared'] = {'socket': '/private/owner.sock'}
        with self.assertRaisesRegex(ValueError, 'socket and run_id'):
            shared.configured_spec(config, True)

    def test_checkpoint_metadata_change_changes_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "engram_layer_ids": [2]}))
            key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "weights.safetensors"}}))
            shard = model / "weights.safetensors"
            shard.write_bytes(b"metadata-fixture")
            first, tables = shared.checkpoint_tables(model)
            self.assertEqual(set(tables), {2})
            config = SimpleNamespace(
                additional_config={'hyv4_flash_engram_shared': {
                    'socket': directory + '/owner.sock', 'run_id': '0' * 32}},
                parallel_config=SimpleNamespace(tensor_parallel_size=1),
                load_config=SimpleNamespace(load_format='safetensors'),
                model_config=SimpleNamespace(model=directory))
            self.assertEqual(shared.configured_spec(config, True).checkpoint_id, first)
            shard.write_bytes(b"changed-metadata-fixture")
            second, _ = shared.checkpoint_tables(model)
            self.assertNotEqual(first, second)
            (model / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "engram_layer_ids": [2, 12]}))
            with self.assertRaises(ValueError):
                shared.checkpoint_tables(model)

    def test_socket_directory_must_be_private(self):
        with tempfile.TemporaryDirectory() as directory:
            os.chmod(directory, 0o755)
            spec = shared.SharedEngramSpec(directory + "/owner.sock", "0" * 32, "0" * 64)
            with self.assertRaises(ValueError):
                shared.SharedEngramOwner(spec)


if __name__ == "__main__":
    unittest.main()
