"""CPU contracts using real Core parameter loaders, not copied sharding."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import pytest
from hcu_vllm_das.glm4_nn import pack_linear,nn_gemm
from vllm.model_executor import parameter as pm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from tests.vllm036.test_nn_sharded_export import exporter

def param(data,rank,tp):
    with patch.object(pm,"get_tensor_model_parallel_rank",return_value=rank), patch.object(pm,"get_tensor_model_parallel_world_size",return_value=tp):
        return pm.ModelWeightParameter(data=data,input_dim=1,output_dim=0,weight_loader=lambda *args: None)

def layer(p):
    m=torch.nn.Module();m.weight=p;m.quant_method=UnquantizedLinearMethod()
    return m


@pytest.mark.parametrize('mode', [None, 'zero_copy', 'copy'])
def test_ipc_admission_preserves_zero_copy_pointer_and_copy_independence(monkeypatch, mode):
    from hcu_vllm_das import glm4_nn

    daemon = torch.randn(6, 4, dtype=torch.bfloat16)
    projection = layer(param(daemon.clone() if mode == 'copy' else daemon, 0, 1))
    pointer = projection.weight.data_ptr()
    dispatch = projection.quant_method._gemm_impl
    config = NS(model_config=NS(hf_config=NS(model_type='glm4'), runner_type='generate',
                               quantization=None, dtype=torch.bfloat16),
                parallel_config=NS(pipeline_parallel_size=1),
                load_config=NS(load_format='ipc_cache', model_loader_extra_config=(
                    {} if mode is None else {'mode': mode})))
    monkeypatch.setattr('hcu_adapter.bridges.vllm.detect_hcu',
                        lambda: NS(detected=True, architecture='gfx936'))
    if glm4_nn.applies_to(NS(vllm_config=config)):
        glm4_nn.pack_linear(projection)
        assert projection.weight.data_ptr() != daemon.data_ptr()
        assert projection.weight.stride() == (1, 6)
    else:
        glm4_nn.after_load(NS(vllm_config=config))
        assert projection.weight.data_ptr() == pointer == daemon.data_ptr()
        assert projection.quant_method._gemm_impl is dispatch
    torch.testing.assert_close(projection.weight, daemon, rtol=0, atol=0)


def test_uva_offloaded_weight_retains_core_storage_and_dispatch():
    projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    weight = projection.weight
    weight._vllm_is_uva_offloaded = True
    pointer, strides = weight.data_ptr(), weight.stride()
    dispatch = projection.quant_method._gemm_impl
    expected = weight.detach().clone()

    assert not pack_linear(projection)

    assert projection.weight is weight
    assert weight.data_ptr() == pointer and weight.stride() == strides
    assert weight._vllm_is_uva_offloaded
    assert not getattr(weight, "_hcu_glm4_nn_layout", False)
    assert projection.quant_method._gemm_impl is dispatch
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize("max_tensors_per_shard", [1, 2, 3])
def test_sharded_export_bounds_live_cpu_copies_to_current_shard(
    tmp_path, monkeypatch, max_tensors_per_shard,
):
    import weakref
    from safetensors import torch as safetensors_torch
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader import ShardedStateLoader
    from hcu_vllm_das.glm4_nn import _save_sharded_state

    model = torch.nn.Module()
    restored = torch.nn.Module()
    expected = {}
    pointers = {}
    for index in range(8):
        name = f"projection_{index}"
        projection = layer(param(torch.randn(32, 32, dtype=torch.bfloat16), 0, 1))
        model.add_module(name, projection)
        restored.add_module(name, layer(param(torch.empty_like(projection.weight), 0, 1)))
        expected[name + ".weight"] = projection.weight.detach().clone()
        pack_linear(projection)
        pointers[name] = projection.weight.data_ptr()
    model.alias = model.projection_0
    restored.alias = restored.projection_0
    original_to = torch.Tensor.to
    original_save = safetensors_torch.save_file
    copies, live_counts = [], []

    def track_copy(tensor, *args, **kwargs):
        result = original_to(tensor, *args, **kwargs)
        if not tensor.is_contiguous() and kwargs.get("copy"):
            copies.append(weakref.ref(result))
        return result

    def track_save(tensors, filename, **kwargs):
        live_counts.append(sum(reference() is not None for reference in copies))
        assert live_counts[-1] <= max_tensors_per_shard
        original_save(tensors, filename, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", track_copy)
    monkeypatch.setattr(safetensors_torch, "save_file", track_save)
    monkeypatch.setattr(ShardedStateLoader, "_render_default_pattern", staticmethod(
        lambda pattern=None, *, part: f"model-rank-0-part-{part}.safetensors",
    ))

    _save_sharded_state(NS(model_runner=NS(model=model)), str(tmp_path),
                        max_size=2048 * max_tensors_per_shard)

    assert len(copies) == 8
    assert len(live_counts) == (8 + max_tensors_per_shard - 1) // max_tensors_per_shard
    assert all(reference() is None for reference in copies)
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    loader.load_weights(restored, NS(model=str(tmp_path), model_weights=None, revision=None))
    for name, projection in model.named_children():
        assert projection.weight.data_ptr() == pointers[name]
        torch.testing.assert_close(restored.get_submodule(name).weight,
                                   expected[name + ".weight"], rtol=0, atol=0)
    assert restored.alias.weight is restored.projection_0.weight


@pytest.mark.parametrize("max_size", [None, 2048, 3072, 4096])
@pytest.mark.parametrize("pattern", [None, "weights-{rank}-{part}.safetensors"])
def test_streaming_export_preserves_core_filenames_keys_and_values(
    tmp_path, monkeypatch, max_size, pattern,
):
    from safetensors.torch import load_file
    import vllm.distributed as distributed
    from vllm.model_executor.model_loader import ShardedStateLoader
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint, _save_sharded_state

    monkeypatch.setattr(distributed, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: NS(world_size=1))
    monkeypatch.setattr(distributed, "get_pp_group", lambda: NS(world_size=1))
    model = torch.nn.Module()
    for index in range(3):
        projection = layer(param(torch.randn(32, 32, dtype=torch.bfloat16), 0, 1))
        model.add_module(f"projection_{index}", projection)
        pack_linear(projection)
    model.alias = model.projection_0
    model.register_buffer("buffer", torch.arange(8))
    model.register_buffer("slice", model.buffer[2:4])
    model.register_buffer("empty", torch.empty(0))
    reference, actual = tmp_path / "reference", tmp_path / "actual"
    reference.mkdir()
    actual.mkdir()

    ShardedStateLoader.save_model(_LogicalCheckpoint(model), str(reference),
                                 pattern=pattern, max_size=max_size)
    _save_sharded_state(NS(model_runner=NS(model=model)), str(actual),
                        pattern=pattern, max_size=max_size)

    assert sorted(path.name for path in reference.iterdir()) == sorted(
        path.name for path in actual.iterdir())
    for path in reference.iterdir():
        expected = load_file(path)
        tensors = load_file(actual / path.name)
        assert tensors.keys() == expected.keys()
        for name, tensor in tensors.items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("output_size,input_size", [(1, 4), (6, 1), (1, 1), (6, 4)])
@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nn_packing_handles_singleton_dimensions(output_size, input_size, batch_shape, with_bias):
    torch.manual_seed(17)
    expected = torch.randn(output_size, input_size, dtype=torch.bfloat16)
    projection = layer(param(expected.clone(), 0, 1))
    weight = projection.weight
    inputs = torch.randn(*batch_shape, input_size, dtype=torch.bfloat16)
    bias = torch.randn(output_size, dtype=torch.bfloat16) if with_bias else None

    assert pack_linear(projection)
    assert projection.weight is weight
    assert weight.stride() == (1, output_size)
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        projection.quant_method.apply(projection, inputs, bias),
        torch.nn.functional.linear(inputs, expected, bias), rtol=0.02, atol=0.02,
    )
    pointer = weight.data_ptr()
    assert not pack_linear(projection)
    assert weight.data_ptr() == pointer


def test_core_qkv_loader_before_and_after_nn():
    torch.manual_seed(7)
    q=torch.randn(192,24,dtype=torch.bfloat16);k=torch.randn(8,24,dtype=torch.bfloat16);v=k*0.5
    for tp in (2,8):
      for rank in range(tp):
        nq=192//tp;nk=8//min(tp,2);rep=max(tp//2,1)
        p=param(torch.empty(nq+2*nk,24,dtype=torch.bfloat16),rank,tp)
        m=layer(p)
        for scale in (1,0.5):
          for name,src,off,sz in (("q",q,0,nq),("k",k,nq,nk),("v",v,nq+nk,nk)):
            p.load_qkv_weight(src*scale,shard_id=name,shard_offset=off,shard_size=sz,num_heads=rep)
          expected=torch.cat((q[rank*nq:(rank+1)*nq],k[(rank//rep)*nk:(rank//rep+1)*nk],v[(rank//rep)*nk:(rank//rep+1)*nk]))*scale
          assert torch.equal(p,expected)
          original_id=id(p);pack_linear(m)
          assert id(m.weight)==original_id and m.weight.input_dim==1 and m.weight.output_dim==0
          x=torch.randn(3,24,dtype=torch.bfloat16)*0.1
          torch.testing.assert_close(m.quant_method.apply(m,x),torch.nn.functional.linear(x,expected),rtol=0.02,atol=0.02)

def test_core_merged_and_row_loaders_after_nn():
    torch.manual_seed(8)
    gate=torch.randn(32,24,dtype=torch.bfloat16);up=gate*0.5
    row=torch.randn(12,32,dtype=torch.bfloat16)
    for tp in (2,8):
      for rank in range(tp):
        n=32//tp
        p=param(torch.empty(2*n,24,dtype=torch.bfloat16),rank,tp);m=layer(p)
        # Loading after packing must preserve original Core dimensional metadata.
        pack_linear(m)
        p.load_merged_column_weight(gate,shard_offset=0,shard_size=n)
        p.load_merged_column_weight(up,shard_offset=n,shard_size=n)
        assert torch.equal(p,torch.cat((gate[rank*n:(rank+1)*n],up[rank*n:(rank+1)*n])))
        p=param(torch.empty(12,n,dtype=torch.bfloat16),rank,tp);m=layer(p);pack_linear(m)
        p.load_row_parallel_weight(row)
        assert torch.equal(p,row[:,rank*n:(rank+1)*n])
        x=torch.randn(3,n,dtype=torch.bfloat16)*0.1
        torch.testing.assert_close(m.quant_method.apply(m,x),torch.nn.functional.linear(x,row[:,rank*n:(rank+1)*n]),rtol=0.02,atol=0.02)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("qwen_hook_first", [False, True])
def test_worker_sharded_export_and_core_reload_preserve_live_nn_weights(
    exporter, tmp_path, monkeypatch, qwen_hook_first, tied,
):
    from hcu_vllm_das.glm4_nn import _install_sharded_state_export
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader import ShardedStateLoader
    from vllm.v1.worker.gpu_worker import Worker

    torch.manual_seed(14)
    expected = torch.randn(6, 4, dtype=torch.bfloat16)
    bias = torch.randn(6, dtype=torch.bfloat16)
    model = torch.nn.Module()
    model.projection = layer(param(expected.clone(), 0, 1))
    model.projection.bias = torch.nn.Parameter(bias.clone())
    if tied:
        model.alias = model.projection
    if qwen_hook_first:
        exporter[0].install()
    pack_linear(model.projection)
    weight = model.projection.weight
    pointer, loader = weight.data_ptr(), weight.weight_loader
    worker = object.__new__(Worker)
    worker.model_runner = NS(model=model)
    _install_sharded_state_export(worker)
    exporter = worker.save_sharded_state.__func__
    _install_sharded_state_export(worker)
    assert worker.save_sharded_state.__func__ is exporter
    monkeypatch.setattr(ShardedStateLoader, "_render_default_pattern", staticmethod(
        lambda pattern=None, *, part: f"model-rank-0-part-{part}.safetensors",
    ))

    worker.save_sharded_state(str(tmp_path), max_size=expected.numel() * expected.element_size())

    assert model.projection.weight is weight
    assert weight.data_ptr() == pointer and weight.stride() == (1, 6)
    assert weight.weight_loader is loader
    assert model.state_dict()["projection.weight"].data_ptr() == pointer
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    restored = torch.nn.Module()
    restored.projection = layer(param(torch.empty_like(expected), 0, 1))
    restored.projection.bias = torch.nn.Parameter(torch.empty_like(bias))
    if tied:
        restored.alias = restored.projection
    checkpoint_loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    checkpoint_loader.load_weights(restored, NS(model=str(tmp_path), model_weights=None, revision=None))
    torch.testing.assert_close(restored.projection.weight, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.projection.bias, bias, rtol=0, atol=0)
    if tied:
        assert restored.alias.weight is restored.projection.weight
    pack_linear(restored.projection)
    inputs = torch.randn(3, 4, dtype=torch.bfloat16)
    torch.testing.assert_close(
        restored.projection.quant_method.apply(restored.projection, inputs, bias),
        torch.nn.functional.linear(inputs, expected, bias), rtol=0.02, atol=0.02,
    )


def test_checkpoint_view_does_not_replace_live_state_dict_tensors():
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint

    model = torch.nn.Module()
    model.projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    pack_linear(model.projection)
    weight = model.projection.weight
    snapshot = _LogicalCheckpoint(model).state_dict()["projection.weight"]
    assert snapshot.is_contiguous() and snapshot.device.type == "cpu"
    assert snapshot.data_ptr() != weight.data_ptr()
    torch.testing.assert_close(snapshot, weight, rtol=0, atol=0)
    replacement = torch.randn_like(weight)
    with torch.no_grad():
        model.state_dict()["projection.weight"].copy_(replacement)
    torch.testing.assert_close(weight, replacement, rtol=0, atol=0)
    assert weight.stride() == (1, 6)


def test_checkpoint_view_preserves_named_parameter_options_and_aliases():
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint

    model = torch.nn.Module()
    model.projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    model.alias = model.projection
    pack_linear(model.projection)
    checkpoint = _LogicalCheckpoint(model)
    for recurse in (False, True):
        for remove_duplicate in (False, True):
            options = dict(prefix="model", recurse=recurse, remove_duplicate=remove_duplicate)
            expected = dict(model.named_parameters(**options))
            actual = dict(checkpoint.named_parameters(**options))
            assert actual.keys() == expected.keys()
            assert all(actual[name] is parameter for name, parameter in expected.items())


def test_checkpoint_snapshot_preserves_exact_weight_aliases():
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint

    model = torch.nn.Module()
    model.projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    model.alias = model.projection
    pack_linear(model.projection)
    pointer = model.projection.weight.data_ptr()

    snapshot = _LogicalCheckpoint(model).state_dict()

    assert snapshot["projection.weight"] is snapshot["alias.weight"]
    assert snapshot["projection.weight"].is_contiguous()
    assert snapshot["projection.weight"].data_ptr() != pointer
    assert model.projection.weight.data_ptr() == pointer
    torch.testing.assert_close(snapshot["projection.weight"], model.projection.weight, rtol=0, atol=0)


@pytest.mark.parametrize("view_kind", ["slice", "offset_slice", "transpose"])
@pytest.mark.parametrize("view_first", [False, True])
def test_checkpoint_snapshot_refuses_distinct_shared_storage_views(view_first, view_kind):
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint

    projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    pack_linear(projection)
    model = torch.nn.Module()
    weight = projection.weight.detach()
    shared_views = {"slice": weight[:3], "offset_slice": weight[1:4], "transpose": weight.t()}
    buffers = [("weight", projection.weight.detach()),
               ("view", shared_views[view_kind])]
    for name, tensor in reversed(buffers) if view_first else buffers:
        model.register_buffer(name, tensor)
    pointer = projection.weight.data_ptr()

    with pytest.raises(RuntimeError, match="distinct views of shared storage"):
        _LogicalCheckpoint(model).state_dict()

    assert projection.weight.data_ptr() == pointer
    assert projection.weight.stride() == (1, 6)


def test_checkpoint_snapshot_retains_core_contiguous_view_filtering():
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint
    from vllm.model_executor.model_loader import ShardedStateLoader

    model = torch.nn.Module()
    weight = torch.randn(6, 4, dtype=torch.bfloat16)
    model.register_buffer("weight", weight)
    model.register_buffer("view", weight[1:4])

    snapshot = _LogicalCheckpoint(model).state_dict()

    assert snapshot["weight"].data_ptr() == weight.data_ptr()
    assert snapshot["view"].data_ptr() == model.view.data_ptr()
    assert ShardedStateLoader._filter_subtensors(snapshot).keys() == {"weight"}


def test_sharded_export_refuses_foreign_instance_override():
    from hcu_vllm_das.glm4_nn import _install_sharded_state_export

    worker = NS(save_sharded_state=lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="foreign sharded-state exporter"):
        _install_sharded_state_export(worker)
