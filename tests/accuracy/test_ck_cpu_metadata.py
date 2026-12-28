"""CPU scheduler snapshots must survive reused buffers without stale bounds."""
import torch

from vllm_hcu.patch.worker.op_opt._ck_gdn_prefill import _HOST_BOUNDS, _install_cpu_metadata


def test_preserves_builder_result_and_refreshes_reused_tensor():
    returned = (object(), object())

    class Builder:
        calls = 0

        def _build_chunk_metadata(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
            self.calls += 1
            return returned

    assert _install_cpu_metadata(Builder, lambda: True)
    assert not _install_cpu_metadata(Builder, lambda: True)
    builder = Builder()
    device_tensor = torch.empty(4, dtype=torch.int32)
    cpu = torch.tensor([0, 1, 65, 132], dtype=torch.int32)
    assert builder._build_chunk_metadata(device_tensor, cpu, 'cpu') is returned
    first = getattr(device_tensor, _HOST_BOUNDS)
    assert first == (0, 1, 65, 132)
    cpu.copy_(torch.tensor([0, 64, 129, 2048]))
    assert first == (0, 1, 65, 132)
    assert builder._build_chunk_metadata(device_tensor, cpu, 'cpu') is returned
    assert getattr(device_tensor, _HOST_BOUNDS) == (0, 64, 129, 2048)
    assert builder.calls == 2


def test_mixed_decode_prefill_rebased_bounds():
    class Builder:
        def _build_chunk_metadata(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
            return prefill_query_start_loc_cpu.clone(), None

    _install_cpu_metadata(Builder, lambda: True)
    all_cpu = torch.tensor([0, 1, 2, 3, 640, 832], dtype=torch.int64)
    prefill_cpu = all_cpu[3:] - 3
    prefill_device = prefill_cpu.clone()
    Builder()._build_chunk_metadata(prefill_device, prefill_cpu, 'cpu')
    assert getattr(prefill_device, _HOST_BOUNDS) == (0, 637, 829)
