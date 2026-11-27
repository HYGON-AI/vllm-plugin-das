# SPDX-License-Identifier: Apache-2.0
"""CPU conversion against an independent scalar reference."""
import pytest
import torch

from vllm_hcu.hisparse.index_convert import logical_to_global_indices


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('stride', [4, 7])
def test_batched_reference(dtype, stride):
    table = torch.tensor([[4, 0, 2], [1, -1, 8], [9, 3, 5]], dtype=dtype)
    indices = torch.tensor([[[0, 3, 4, 7, 8, 20]], [[-1, 4, 11, 12, 1, 2]],
                            [[8, 0, 3, -3, 2, 5]], [[0, 1, 2, 3, 4, 5]]], dtype=dtype)
    reqs = torch.tensor([2, 0, 1, -1], dtype=dtype)
    lengths = torch.tensor([9, 10, 12])
    expected = torch.full(indices.shape, -1, dtype=torch.int64)
    for row, request in enumerate(reqs.tolist()):
        for head in range(indices.shape[1]):
            for k, pos in enumerate(indices[row, head].tolist()):
                if 0 <= request < table.shape[0] and 0 <= pos < lengths[request]:
                    page, offset = divmod(pos, 4)
                    if page < table.shape[1] and table[request, page] > 0:
                        expected[row, head, k] = int(table[request, page]) * stride + offset
    actual, counts = logical_to_global_indices(indices, reqs, table, block_size=4,
                                               block_stride_rows=stride, seq_lens=lengths)
    assert torch.equal(actual, expected)
    assert torch.equal(counts, (expected >= 0).sum(-1).to(torch.int32))


@pytest.mark.parametrize('shape,table_shape', [((0, 3), (0, 0)), ((3, 0), (2, 0)), ((2, 4), (0, 3))])
def test_empty_inputs(shape, table_shape):
    ids, counts = logical_to_global_indices(torch.zeros(shape, dtype=torch.int64),
                                            torch.zeros(shape[0], dtype=torch.int32),
                                            torch.empty(table_shape, dtype=torch.int64), block_size=2)
    assert ids.shape == shape and bool((ids == -1).all())
    assert not counts.any()


def test_host_block_zero_and_out_of_range_requests():
    ids, counts = logical_to_global_indices(torch.tensor([[0, 1], [0, 1], [0, 1]]),
                                            torch.tensor([0, 99, -2]), torch.tensor([[0]]),
                                            block_size=2, null_block_id=None)
    assert ids.tolist() == [[0, 1], [-1, -1], [-1, -1]]
    assert counts.tolist() == [2, 0, 0]


@pytest.mark.parametrize('kwargs', [{'block_size': 0}, {'block_size': 4, 'block_stride_rows': 2}])
def test_invalid_layout(kwargs):
    with pytest.raises(ValueError):
        logical_to_global_indices(torch.tensor([[0]]), torch.tensor([0]), torch.tensor([[1]]), **kwargs)


def test_non_cpu_and_non_integer_rejected():
    with pytest.raises(ValueError, match='CPU'):
        logical_to_global_indices(torch.empty((1, 1), device='meta', dtype=torch.int64),
                                  torch.tensor([0]), torch.tensor([[1]]), block_size=2)
    with pytest.raises(ValueError, match='CPU'):
        logical_to_global_indices(torch.tensor([[0.0]]), torch.tensor([0]), torch.tensor([[1]]), block_size=2)
