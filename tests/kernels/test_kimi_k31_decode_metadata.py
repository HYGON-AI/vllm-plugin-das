# SPDX-License-Identifier: Apache-2.0
"""Compare every metadata field and persistent scratch byte with upstream."""
from dataclasses import fields
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.patch.worker.op_opt._kimi_k3_decode_metadata import (
    decode_shape, try_build,
)


def cpu_inputs(lengths, drafts=None, num_spec=7):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    builder = NS(
        use_spec_decode=True, use_full_cuda_graph=True, num_spec=num_spec,
        decode_cudagraph_max_bs=128,
        kv_cache_spec=NS(num_speculative_blocks=num_spec, block_size=16),
        vllm_config=NS(cache_config=NS(mamba_cache_mode="align")),
    )
    common = NS(num_reqs=len(lengths), num_actual_tokens=offsets[-1],
                query_start_loc_cpu=torch.tensor(offsets, dtype=torch.int32))
    drafts = torch.tensor(drafts if drafts is not None else
                          [length-1 for length in lengths], dtype=torch.int32)
    return builder, common, drafts


@pytest.mark.parametrize("lengths,expected", [
    ((8,) * 16, (16, 128)),
    ((8, 3, 1, 0), (3, 12)),
    ((8, 0, 0), (1, 8)),
    ((1, 1), None),
    ((0, 0), None),
    ((8, 0, 8), None),
    ((9,), None),
    ((8,) * 17, None),
])
def test_decode_gate(lengths, expected):
    builder, common, drafts = cpu_inputs(lengths)
    assert decode_shape(builder, common, drafts) == expected


@pytest.mark.parametrize("change", ["no_graph", "no_spec", "cache_all", "blocks"])
def test_unsupported_builder_keeps_upstream(change):
    builder, common, drafts = cpu_inputs((8, 8))
    if change == "no_graph": builder.use_full_cuda_graph = False
    elif change == "no_spec": builder.use_spec_decode = False
    elif change == "cache_all": builder.vllm_config.cache_config.mamba_cache_mode = "all"
    else: builder.kv_cache_spec.num_speculative_blocks = 3
    assert decode_shape(builder, common, drafts) is None


def test_prefill_and_nonprefix_masks_keep_upstream():
    builder, common, drafts = cpu_inputs((8, 4), (7, -1))
    assert decode_shape(builder, common, drafts) is None
    builder, common, drafts = cpu_inputs((8, 8, 8), (7, -1, 7))
    assert decode_shape(builder, common, drafts) is None


@pytest.mark.parametrize("num_spec", [4, 5])
def test_reduced_draft_tokens_shape(num_spec):
    builder, common, drafts = cpu_inputs((num_spec + 1,) * 16, num_spec=num_spec)
    assert decode_shape(builder, common, drafts) == (16, (num_spec + 1) * 16)


_BUFFERS = (
    "spec_state_indices_tensor", "non_spec_state_indices_tensor",
    "spec_sequence_masks", "spec_token_indx", "non_spec_token_indx",
    "spec_query_start_loc", "non_spec_query_start_loc", "num_accepted_tokens",
)


@pytest.mark.parametrize("rows,active,width,column_stride", [
    (1, 1, 8, 1), (16, 16, 8, 1), (4, 3, 8, 1),
    (17, 9, 4, 2), (33, 1, 2, 2), (16, 16, 5, 1), (16, 16, 6, 1),
])
def test_stage_kernel_interpreter_preserves_all_scratch_tails(
        rows, active, width, column_stride):
    # Run the production tl.load/store indexing against host pointers. This
    # tests the fused kernel while other containers own the HCUs.
    from triton.runtime.interpreter import InterpretedFunction
    from vllm_hcu.patch.worker.op_opt import _kimi_k3_decode_metadata as fused

    backing = torch.arange(rows * 96 * column_stride, dtype=torch.int32)
    table = backing.reshape(rows, 96 * column_stride)[:, ::column_stride]
    seq = torch.arange(rows, dtype=torch.int32) * 17
    query = torch.cat((torch.tensor([0]), torch.full((active,), width).cumsum(0),
                       torch.full((rows-active,), active * width))).to(torch.int32)
    accepted = torch.arange(rows, dtype=torch.int32) % width + 1
    shapes = [(rows + 4, width), (rows + 4,), (rows + 5,),
              (rows + 4,), (rows * width + 16,)]
    outputs = [torch.full(shape, True if i == 1 else -97,
                          dtype=torch.bool if i == 1 else torch.int32)
               for i, shape in enumerate(shapes)]
    expected = [out.clone() for out in outputs]
    first = ((seq[:active] - 1) // 16).clamp_min(0)
    expected[0][:active] = table[:active].gather(
        1, (first[:, None] + torch.arange(width)).long())
    expected[0][active:rows] = 0
    expected[1][:rows] = torch.arange(rows) < active
    expected[2][:rows + 1] = query
    expected[3][:active] = accepted[:active]
    expected[3][active:rows] = 1
    expected[4][:active * width] = torch.arange(active * width)
    kernel = InterpretedFunction(fused._stage_decode.fn)
    kernel[(1,)](
        table, seq, query, accepted, *outputs,
        TABLE_ROW=table.stride(0), TABLE_COL=table.stride(1),
        ROWS=rows, ACTIVE=active, TOKENS=active * width, WIDTH=width,
        PAGE_SIZE=16,
        BLOCK=fused.triton.next_power_of_2(max(rows * width, rows + 1)),
        num_warps=4,
    )
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def gpu_builder(num_spec=7):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.kv_cache_interface import MambaSpec

    builder = object.__new__(GDNAttentionMetadataBuilder)
    config, _, _ = cpu_inputs((num_spec + 1,), num_spec=num_spec)
    builder.__dict__.update(config.__dict__)
    builder.kv_cache_spec = MambaSpec(block_size=16, shapes=((1,), (1,)),
                                     dtypes=(torch.float32, torch.float32),
                                     num_speculative_blocks=num_spec)
    for name in _BUFFERS:
        shape = ((128, num_spec + 1) if name == "spec_state_indices_tensor" else
                 (128 * (num_spec + 1),) if name in ("spec_token_indx", "non_spec_token_indx") else
                 (129,) if "query_start_loc" in name else (128,))
        dtype = torch.bool if name == "spec_sequence_masks" else torch.int32
        setattr(builder, name, torch.full(shape, True if dtype == torch.bool else
                                         -97, device="cuda", dtype=dtype))
    return builder


@pytest.mark.parametrize("lengths,num_spec", [
    ((8,) * 16, 7), ((8, 3, 1, 0), 7), ((8, 0, 0), 7), ((5,) * 16, 4), ((6,) * 16, 5),
    *[((6,) * rows, 5) for rows in range(1, 16)],
])
@pytest.mark.hcu
def test_fused_decode_metadata_matches_stock_and_refreshes(lengths, num_spec):
    if not torch.cuda.is_available():
        pytest.skip("HCU is required")
    native, fused = gpu_builder(num_spec), gpu_builder(num_spec)
    _, common, drafts = cpu_inputs(lengths, num_spec=num_spec)
    rows = common.num_reqs
    common.query_start_loc = common.query_start_loc_cpu.to("cuda")
    common.seq_lens = torch.tensor([256 + i * 17 if n else 0
                                   for i, n in enumerate(lengths)],
                                  device="cuda", dtype=torch.int32)
    common.block_table_tensor = torch.arange(rows * 80, device="cuda",
                                             dtype=torch.int32).reshape(rows, 80)
    accepted = torch.arange(rows, device="cuda", dtype=torch.int32) % (num_spec + 1) + 1
    for _ in range(2):
        expected = native.build(0, common, accepted, drafts)
        actual = try_build(fused, common, accepted, drafts)
        assert actual is not None
        torch.cuda.synchronize()
        for field in fields(expected):
            lhs, rhs = getattr(actual, field.name), getattr(expected, field.name)
            if torch.is_tensor(rhs):
                assert lhs.dtype == rhs.dtype and lhs.shape == rhs.shape
                torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
            else:
                assert lhs == rhs, field.name
        for name in _BUFFERS:
            torch.testing.assert_close(getattr(native, name), getattr(fused, name),
                                       rtol=0, atol=0)
        assert actual.spec_state_indices_tensor.data_ptr() == fused.spec_state_indices_tensor.data_ptr()
        assert actual.spec_query_start_loc.data_ptr() == fused.spec_query_start_loc.data_ptr()
        # Reused addresses must reflect the next step's new state slots.
        common.block_table_tensor.add_(3)
        common.seq_lens.add_(16)
        accepted.add_(1).clamp_(max=num_spec + 1)


@pytest.mark.hcu
def test_decode_batch_changes_reuse_compiled_kernel():
    if not torch.cuda.is_available():
        pytest.skip("HCU is required")
    from vllm_hcu.patch.worker.op_opt import _kimi_k3_decode_metadata as fused

    builder = gpu_builder(num_spec=5)
    first_cache_size = None
    for lengths in [(6,) * rows for rows in range(16, 0, -1)] + [(6, 3, 1, 0)]:
        _, common, drafts = cpu_inputs(lengths, num_spec=5)
        rows = common.num_reqs
        common.query_start_loc = common.query_start_loc_cpu.to("cuda")
        common.seq_lens = torch.full((rows,), 256, device="cuda", dtype=torch.int32)
        common.block_table_tensor = torch.arange(rows * 80, device="cuda", dtype=torch.int32).reshape(rows, 80)
        accepted = torch.ones(rows, device="cuda", dtype=torch.int32)
        assert fused.try_build(builder, common, accepted, drafts) is not None
        torch.cuda.synchronize()
        # This checks the actual JIT cache, including Triton's scalar
        # alignment/value specializations; changing tail batches must not
        # add a new compiled module on the latency-sensitive request path.
        count = len(fused._stage_decode.device_caches[torch.cuda.current_device()][0])
        if first_cache_size is None:
            first_cache_size = count
        assert count == first_cache_size, (lengths, first_cache_size, count)
