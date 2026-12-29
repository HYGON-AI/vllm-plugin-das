# SPDX-License-Identifier: Apache-2.0
import ctypes
import functools
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hcu_vllm_das import qwen4_ipc_agrs as ipc
from hcu_vllm_das.moe.int8_asm import ipc_prequant


@pytest.fixture
def packaged(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_HCU_IPC_AGRS_LIB", raising=False)
    monkeypatch.setattr(ipc, "__file__", str(tmp_path / "qwen4_ipc_agrs.py"))
    monkeypatch.setattr(ipc.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ipc.torch.cuda, "current_device", lambda: 0)
    props = SimpleNamespace(gcnArchName="gfx936:sramecc+")
    monkeypatch.setattr(ipc.torch.cuda, "get_device_properties", lambda _: props)
    library = tmp_path / "_gfx936" / "libipc_agrs_v1.so"
    library.parent.mkdir()
    library.touch()
    return library, props


def test_library_priority(packaged, monkeypatch, tmp_path):
    library, _ = packaged
    assert ipc._default_lib_path() == library
    override = tmp_path / "custom.so"
    monkeypatch.setenv("VLLM_HCU_IPC_AGRS_LIB", str(override))
    assert ipc._default_lib_path() == override
    monkeypatch.delenv("VLLM_HCU_IPC_AGRS_LIB")
    library.unlink()
    assert ipc._default_lib_path() == Path("~/.local/lib/vllm-hcu/libipc_agrs_v1.so").expanduser()


@pytest.mark.parametrize("has_fused", [False, True])
def test_quant_library_abi(packaged, monkeypatch, has_fused):
    class Library:
        def __getattr__(self, name):
            if not has_fused and name == "ipc_quant_ag_bf16_2gpu_launch":
                raise AttributeError(name)
            function = SimpleNamespace()
            setattr(self, name, function)
            return function

    monkeypatch.delenv("VLLM_HCU_IPC_AGRS", raising=False)
    monkeypatch.setattr(ipc.ctypes, "CDLL", lambda path: Library())
    lib = ipc._load_ipc_agrs_lib.__wrapped__()
    original = lib.ipc_quant_ag_2gpu_launch.argtypes
    assert len(original) == 21
    fused = getattr(lib, "ipc_quant_ag_bf16_2gpu_launch", None)
    if has_fused:
        assert fused.argtypes == [*original, ctypes.c_void_p]
        assert fused.restype == ctypes.c_int
    else:
        assert fused is None


def test_non_gfx936_workers_skip_packaged_binary_and_build(packaged, monkeypatch, tmp_path):
    _, props = packaged
    props.gcnArchName = "gfx928"
    assert ipc._default_lib_path() is None
    override = tmp_path / "custom.so"
    monkeypatch.setenv("VLLM_HCU_IPC_AGRS_LIB", str(override))
    assert ipc._default_lib_path() is None
    override.touch()
    assert ipc._default_lib_path() == override


@pytest.mark.parametrize("backend", ["auto", "triton", "aiter"])
def test_int8_carrier_requires_matching_experts(backend):
    scheme = {
        "weights": SimpleNamespace(type="int", num_bits=8, symmetric=True, dynamic=False),
        "input_activations": SimpleNamespace(
            type="int", num_bits=8, symmetric=True, dynamic=True, strategy="token"
        ),
    }
    schemes = {"Linear": scheme}
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=backend),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_moe")),
        quant_config=SimpleNamespace(target_scheme_map=schemes),
    )
    assert ipc._can_dispatch_int8(config) is (backend == "aiter")
    schemes["RoutedExperts"] = {}
    assert not ipc._can_dispatch_int8(config)
    schemes["RoutedExperts"] = scheme
    scheme["weights"].num_bits = 4
    assert not ipc._can_dispatch_int8(config)
    config.quant_config = None
    assert not ipc._can_dispatch_int8(config)


@pytest.fixture
def manager_cls(monkeypatch):
    class Manager:
        def __init__(self):
            self.use_ep = True
            self.world_size = 2
            self.cpu_group = object()

        def _get_comm_group(self, sp):
            return self

        def _get_sizes(self, rows, group):
            return [1, 1]

        def dispatch(self, *args, **kwargs):
            return 3

        def dispatch_router_logits(self, *args, **kwargs):
            return 3

        def combine(self, *args, **kwargs):
            return 3

        def combine_into_output(self, *args, **kwargs):
            return 3

        def destroy(self):
            pass

    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(
        get_current_vllm_config_or_none=lambda: object()))
    monkeypatch.setitem(sys.modules, "vllm.distributed.device_communicators.all2all",
                        SimpleNamespace(AgRsAll2AllManager=Manager))
    monkeypatch.setattr(ipc, "_load_ipc_agrs_lib", object)
    monkeypatch.setattr(ipc, "_can_dispatch_int8", lambda cfg: True)
    monkeypatch.setattr(ipc.dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.delenv("VLLM_HCU_IPC_AGRS", raising=False)
    monkeypatch.delenv("VLLM_HCU_IPC_INT8_DISPATCH", raising=False)
    return Manager


@pytest.mark.parametrize("name", [
    "dispatch", "dispatch_router_logits", "combine", "combine_into_output",
])
@pytest.mark.parametrize("decorated", [True, False])
def test_preinstalled_proxy_preserves_all_collectives(manager_cls, name, decorated):
    original = getattr(manager_cls, name)

    def proxy(self, *args, gain, **kwargs):
        return original(self, *args, **kwargs) + gain

    if decorated:
        proxy = functools.wraps(original)(proxy)
    setattr(manager_cls, name, proxy)
    methods = {key: getattr(manager_cls, key) for key in (
        "dispatch", "dispatch_router_logits", "combine", "combine_into_output")}
    ipc.install_ipc_agrs()
    manager = manager_cls()
    assert not manager._hcu_ipc_enabled
    assert all(getattr(manager_cls, key) is fn for key, fn in methods.items())
    assert getattr(manager, name)(gain=7) == 10


@pytest.mark.parametrize("peer", [0, 1, 2])
def test_common_transport_selected_before_first_dispatch(monkeypatch, manager_cls, peer):
    def agree(mode, *, op, group):
        assert mode.device.type == "cpu" and op == ipc.dist.ReduceOp.MIN
        assert mode.item() == 2
        mode.fill_(peer)

    monkeypatch.setattr(ipc.dist, "all_reduce", agree)
    ipc.install_ipc_agrs()
    manager = manager_cls()
    assert manager._hcu_ipc_enabled is (peer > 0)
    assert manager._hcu_ipc_int8 is (peer == 2)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_wrapped_dispatch_preserves_bf16_and_invalidates_edits(
    manager_cls, monkeypatch, inplace, inference
):
    ipc.install_ipc_agrs()
    dispatch = manager_cls.dispatch
    seen = []

    def proxy(self, *args, **kwargs):
        x, weights, ids = dispatch(self, *args, **kwargs)
        seen.append(ipc_prequant(x))
        assert torch.all(x.clone() == 3)
        return (x.add_(7) if inplace else x + 7), weights, ids

    manager_cls.dispatch = proxy
    ipc.install_ipc_agrs()
    assert manager_cls.dispatch is proxy
    manager = manager_cls()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    with torch.inference_mode(inference):
        q = torch.full((2, 2048), 127, dtype=torch.int8)
        s = torch.full((2, 1), 3 / 127)
        w = torch.ones(1, 8)
        ids = torch.zeros(1, 8, dtype=torch.int32)
        comm = SimpleNamespace(rank=0, region_bytes=8192,
                               quant_all_gatherv=lambda *args: (q, s, w, ids))
        manager._hcu_ipc_comms = {id(manager): comm}
        x, _, _ = manager.dispatch(torch.zeros(1, 2048, dtype=torch.bfloat16), w, ids)
        assert seen[0][0] is q and seen[0][1] is s
        assert torch.all(x == 10)
        assert ipc_prequant(x) is None


@pytest.mark.parametrize("mode", ["fused", "legacy", "proxy", "rebound", "error"])
def test_quant_dispatch_writes_once_and_respects_proxies(manager_cls, monkeypatch, mode):
    ipc.install_ipc_agrs()
    manager = manager_cls()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=1))
    w = torch.ones(1, 8)
    ids = torch.zeros(1, 8, dtype=torch.int32)
    x = torch.zeros(1, 2048, dtype=torch.bfloat16)
    buffers = {}
    calls = []
    empty = torch.empty

    def allocate(*args, **kwargs):
        output = empty(*args, **kwargs)
        buffers[output.data_ptr()] = output
        return output

    def launch(*args):
        calls.append(len(args))
        if mode == "error":
            return -2
        buffers[args[3]].fill_(-7)
        buffers[args[4]].fill_(0.25)
        if len(args) == 22:
            assert buffers[args[-1]].dtype == torch.bfloat16
            buffers[args[-1]].fill_(-1.75)
        return 0

    comm = object.__new__(ipc.IpcAgRs2Gpu)
    comm.rank, comm.device = 0, x.device
    comm.region_bytes, comm.slot_bytes = 8192, 16384
    comm.data_ptrs = comm.flag_ptrs = [0, 0]
    comm.call_cnts = torch.zeros(64, dtype=torch.int64)
    comm.lib = SimpleNamespace(ipc_quant_ag_2gpu_launch=launch)
    if mode != "legacy":
        comm.lib.ipc_quant_ag_bf16_2gpu_launch = launch
    manager._hcu_ipc_comms = {id(manager): comm}
    original = comm.quant_all_gatherv

    class Proxy:
        def __getattr__(self, name):
            return getattr(original, name)

        def __call__(self, *args):
            q, scale, weights, indices = original(*args)
            return q, scale * 2, weights, indices

    if mode == "proxy":
        comm.quant_all_gatherv = Proxy()
    if mode == "rebound":
        other = object.__new__(ipc.IpcAgRs2Gpu)
        other.__dict__.update(vars(comm))
        comm.quant_all_gatherv = other.quant_all_gatherv
    monkeypatch.setattr(torch, "empty", allocate)
    if mode == "fused":
        monkeypatch.setattr(torch, "mul", lambda *a, **kw: pytest.fail("redundant BF16 write"))
    with torch.inference_mode():
        if mode == "error":
            with pytest.raises(RuntimeError, match="rc=-2"):
                manager.dispatch(x, w, ids)
            assert calls == [22]
            return
        hidden, _, _ = manager.dispatch(x, w, ids)
        assert calls == [22 if mode == "fused" else 21]
        assert not hidden.is_inference()
        assert torch.all(hidden.clone() == (-3.5 if mode == "proxy" else -1.75))
        assert ipc_prequant(hidden) is not None
        hidden.view(-1).add_(1)
        assert ipc_prequant(hidden) is None


@pytest.mark.parametrize("offset", [True, False])
def test_strided_or_unaligned_output_stays_on_ipc(manager_cls, offset):
    ipc.install_ipc_agrs()
    manager = manager_cls()

    def reduce(x, dst, sizes):
        assert dst.is_contiguous() and dst.data_ptr() % 16 == 0
        return dst.copy_(x.sum(dim=0, keepdim=True))

    comm = SimpleNamespace(can_reduce_scatter=lambda *args: True, reduce_scatterv_into=reduce)
    manager._hcu_ipc_comms = {id(manager): comm}
    storage = torch.full((1, 16), -1, dtype=torch.bfloat16)
    output = storage[:, 1:9] if offset else storage[:, ::2]
    x = torch.ones((2, 8), dtype=torch.bfloat16)
    assert manager.combine_into_output(x, output) is output
    assert torch.all(output == 2)
    assert (storage == -1).sum() == 8


@pytest.mark.parametrize("failure", ["allocation", "peer-allocation", "import", "peer-import"])
def test_setup_agrees_on_failure_and_releases_partial_handles(monkeypatch, failure):
    freed, closed, phases = [], [], []

    def allocate(nbytes, ptr, handle):
        ptr._obj.value = nbytes
        return int(failure == "allocation" and nbytes == 1024)

    def open_handle(handle, ptr):
        ptr._obj.value = 12
        return int(failure == "import" and handle == b"flags")

    def gather(handles, local, group):
        phases.append("allocate")
        assert isinstance(local, str) is (failure == "allocation")
        handles[:] = [local, "missing" if failure == "peer-allocation" else (b"data", b"flags")]

    def agree(failed, group):
        phases.append("import")
        assert failed.item() == int(failure == "import")
        failed.fill_(1)

    lib = SimpleNamespace(ipc_alloc_uncached=allocate, ipc_open_handle=open_handle,
                          ipc_free_uncached=freed.append, ipc_close_handle=closed.append)
    monkeypatch.setattr(ipc.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(ipc.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ipc.dist, "all_gather_object", gather)
    monkeypatch.setattr(ipc.dist, "all_reduce", agree)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    with pytest.raises(RuntimeError, match="IPC .*failed"):
        ipc.IpcAgRs2Gpu(lib, object(), torch.device("cpu"), region_bytes=512)
    assert freed == ([2048] if failure == "allocation" else [2048, 1024])
    assert closed == [12] * {"import": 1, "peer-import": 2}.get(failure, 0)
    assert phases == (["allocate", "import"] if "import" in failure else ["allocate"])


def _check_quant_gather_worker(rank, rendezvous):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    lib = ipc._load_ipc_agrs_lib()
    assert getattr(lib, "ipc_quant_ag_bf16_2gpu_launch", None) is not None
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        comm = ipc.IpcAgRs2Gpu(lib, dist.group.WORLD, device)
        try:
            gen = torch.Generator(device=device).manual_seed(785 + rank)
            for sizes in ([0, 1], [3, 5], [56, 56], [65, 127], [255, 1]):
                n = sizes[rank]
                x = torch.randn((n, 2048), device=device, dtype=torch.bfloat16, generator=gen)
                if n:
                    x[0].zero_()
                if n > 1:
                    # A small negative rounds to INT8 zero, then positive BF16 zero.
                    x[1, 0] = -0.0001
                w = torch.rand((n, 8), device=device, generator=gen)
                for dtype in (torch.int32, torch.int64):
                    ids = torch.randint(256, (n, 8), device=device, dtype=dtype, generator=gen)
                    ref = comm.quant_all_gatherv(x, w, ids, sizes)
                    expected = torch.empty_like(ref[0], dtype=torch.bfloat16)
                    torch.mul(ref[0], ref[1], out=expected)
                    for mixed in (False, True):
                        if mixed and rank:
                            comm.quant_all_gatherv(x, w, ids, sizes)
                            continue
                        out = torch.full_like(expected, float("nan"))
                        got = comm._quant_all_gatherv(x, w, ids, sizes, out)
                        assert all(torch.equal(a, b) for a, b in zip(ref, got))
                        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
        finally:
            comm.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(2)
@pytest.mark.skipif(os.environ.get("VLLM033_HCU_TEST") != "1", reason="requires HCU opt-in")
def test_quant_gather_fused_bf16_bitwise_hcu(tmp_path):
    if not torch.version.hip or torch.cuda.device_count() < 2 or any(
        not torch.cuda.get_device_properties(i).gcnArchName.startswith("gfx936")
        for i in (0, 1)
    ):
        pytest.skip("requires two gfx936 devices")
    torch.multiprocessing.spawn(
        _check_quant_gather_worker, args=((tmp_path / "ipc_gloo").as_uri(),), nprocs=2
    )
