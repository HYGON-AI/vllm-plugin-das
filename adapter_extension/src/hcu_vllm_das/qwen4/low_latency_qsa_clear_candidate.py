# SPDX-License-Identifier: Apache-2.0
"""Bounded removal of a redundant full output clear, preserving padded rows."""
import ast
import hashlib
import inspect
import textwrap
from functools import wraps


def make_candidate(original):
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    function = tree.body[0]
    matches = []
    for i, node in enumerate(function.body):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and ast.unparse(node.value) == 'output.zero_()'):
            matches.append(i)
    if len(matches) != 1:
        raise RuntimeError('QSA implementation changed: expected one direct output.zero_()')
    # All retained split-K/merge paths write the entire active output, including
    # invalid requests or all-invalid selected indices. Padded rows still clear.
    replacement = ast.parse('if output.shape[0] > num_tokens:\n    output[num_tokens:].zero_()').body[0]
    function.body[matches[0]] = replacement
    function.decorator_list = []
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    exec(compile(tree, __file__, 'exec'), namespace)
    rewritten = namespace[function.name]

    @wraps(original)
    def forward(self, layer, query, kv_cache, attn_metadata, output, *, token_to_req):
        import torch
        n = attn_metadata.num_actual_tokens
        supported = (
            self.octave_fmt is None and 1 <= n <= 4
            and query.ndim == output.ndim == 3
            and query.shape[1:] == output.shape[1:] == (16, 256)
            and query.shape[0] >= n and output.shape[0] >= n
            and query.dtype == output.dtype == torch.bfloat16
            and query.device == output.device and query.is_cuda
            and output.stride(-1) == 1
        )
        if supported:
            return rewritten(self, layer, query, kv_cache, attn_metadata, output,
                             token_to_req=token_to_req)
        return original(self, layer, query, kv_cache, attn_metadata, output,
                        token_to_req=token_to_req)

    forward._hcu_qsa_clear_candidate = True
    forward._source_sha256 = hashlib.sha256(source.encode()).hexdigest()
    forward._rewritten_source = ast.unparse(tree)
    return forward
