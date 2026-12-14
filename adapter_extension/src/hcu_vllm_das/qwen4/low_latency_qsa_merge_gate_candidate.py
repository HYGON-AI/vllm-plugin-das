# SPDX-License-Identifier: Apache-2.0
"""Offline QSA split-K merge plus gate, preserving the BF16 attention cut."""
import ast
import inspect
import textwrap
import torch
import triton
import triton.language as tl
from . import low_latency_qsa as retained


@triton.jit
def merge_gate(partial_output_ptr, partial_lse_ptr, output_ptr,
               stride_output_row, stride_output_head, num_rows,
               gate_ptr, stride_gate_row: tl.constexpr, stride_gate_head: tl.constexpr,
               HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr,
               NUM_SPLITS: tl.constexpr, BLOCK_SPLITS: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, BLOCK_SPLITS)
    dims = tl.arange(0, HEAD_DIM)
    mask = splits < NUM_SPLITS
    lse = tl.load(partial_lse_ptr + (splits * num_rows + row) * NUM_QUERY_HEADS + head,
                  mask=mask, other=-float('inf'))
    maximum = tl.max(lse, 0)
    has_values = maximum > -float('inf')
    shifted = tl.where(mask & has_values, lse - maximum, -float('inf'))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, 0)
    partial = tl.load(partial_output_ptr + ((splits[:, None] * num_rows + row)
                      * NUM_QUERY_HEADS + head) * HEAD_DIM + dims[None, :],
                      mask=mask[:, None], other=0.)
    merged = tl.sum(partial * weights[:, None], 0)
    merged = tl.where(denominator > 0, merged / denominator, 0.)
    # The original merge stores BF16, and Inductor then promotes it to FP32.
    rounded = merged.to(output_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.load(gate_ptr + row * stride_gate_row + head * stride_gate_head + dims).to(tl.float32)
    result = rounded * tl.sigmoid(gate)
    tl.store(output_ptr + row * stride_output_row + head * stride_output_head + dims, result)


@triton.jit
def separate_gate(x, gate, out, row_stride: tl.constexpr, head_stride: tl.constexpr,
                  gate_row: tl.constexpr, gate_head: tl.constexpr,
                  out_row: tl.constexpr, out_head: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, D)
    values = tl.load(x + row * row_stride + head * head_stride + dims).to(tl.float32)
    gates = tl.load(gate + row * gate_row + head * gate_head + dims).to(tl.float32)
    tl.store(out + row * out_row + head * out_head + dims, values * tl.sigmoid(gates))


def reference_gate(x, gate, out):
    separate_gate[(x.shape[0], x.shape[1])](x, gate, out, x.stride(0), x.stride(1),
        gate.stride(0), gate.stride(1), out.stride(0), out.stride(1), x.shape[2], num_warps=4)
    return out


def make_launch():
    # Copy only the plugin launcher. Keep the retained partial kernel and profiles.
    source = textwrap.dedent(inspect.getsource(retained.qsa_launch))
    tree = ast.parse(source)
    function = tree.body[0]
    function.args.kwonlyargs.append(ast.arg(arg='gate'))
    function.args.kw_defaults.append(None)
    replacements = 0
    for node in ast.walk(function):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
                and ast.unparse(node.func.value) == 'upstream._qsa_merge_splitk_kernel'):
            node.func.value = ast.Name(id='merge_gate', ctx=ast.Load())
            node.args.extend(ast.parse('gate, gate.stride(0), gate.stride(1)', mode='eval').body.elts)
            replacements += 1
    assert replacements == 1
    ast.fix_missing_locations(tree)
    namespace = dict(retained.qsa_launch.__globals__, merge_gate=merge_gate)
    exec(compile(tree, __file__, 'exec'), namespace)
    launch = namespace['qsa_launch']

    def candidate(q, k, v, idx, table, req, gate, out, *, bn, ns):
        assert q.dtype == gate.dtype == out.dtype == torch.bfloat16
        assert q.shape == gate.shape == out.shape and q.shape[1:] == (16, 256)
        assert 1 <= q.shape[0] <= 4 and ns > 1
        assert gate.stride(2) == 1 and out.stride(2) == 1
        return launch(q, k, v, idx, table, req, out=out, bn=bn, ns=ns, nw=4, bm=16, gate=gate)
    candidate.rewritten_source = ast.unparse(tree)
    return candidate
