"""Provider-free sensitivity checks for the native per-head scale fixture."""

import ast
from pathlib import Path

import pytest


def scale_values(kv_heads):
    source = Path(__file__).with_name("test_e4m3_attention_hcu.py")
    node = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "_scale_values")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_scale_values"](kv_heads)


def test_two_head_scales_retain_the_original_values():
    assert scale_values(2) == (((.5, .75), (1.25, .625)), ((1.25, .5), (.75, 1.5)))


@pytest.mark.parametrize("scale_kind", [0, 1])
@pytest.mark.parametrize("batch", [0, 1])
def test_four_head_scales_detect_modulo_two_indexing(scale_kind, batch):
    row = scale_values(4)[scale_kind][batch]
    assert len(row) == len(set(row)) == 4
    assert all(value > 0 and value != 1 for value in row)
    correct = [8 * scale for scale in row]
    modulo_two = [8 * row[head % 2] for head in range(4)]
    assert correct[:2] == modulo_two[:2]
    assert all(correct[head] != modulo_two[head] for head in (2, 3))


def test_unsupported_head_count_is_not_silently_truncated():
    with pytest.raises(ValueError, match="two or four"):
        scale_values(3)
