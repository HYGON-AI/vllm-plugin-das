# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only regressions for the native W4A8 qualification gate."""

import math

import pytest
import torch

from tests.models.hy_v4 import qualify_flash_w4a8_native as qualifier


@pytest.mark.parametrize('side', ['actual', 'expected', 'both'])
@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf])
def test_nonfinite_outputs_are_rejected(side, value):
    actual = torch.ones(4, device='cpu')
    expected = actual.clone()
    if side in ('actual', 'both'):
        actual[0] = value
    if side in ('expected', 'both'):
        expected[0] = value

    assert qualifier.error(actual, expected)['finite'] is False
    with pytest.raises(AssertionError):
        qualifier.checked(actual, expected)


@pytest.mark.parametrize('metric', ['nrmse', 'max_abs', 'cosine'])
@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf])
def test_nonfinite_error_metrics_are_rejected(monkeypatch, metric, value):
    result = dict(finite=True, nrmse=0.01, max_abs=0.01, cosine=1.0)
    result[metric] = value
    monkeypatch.setattr(qualifier, 'error', lambda *_: result)

    with pytest.raises(AssertionError):
        qualifier.checked(None, None)


@pytest.mark.parametrize('finite,nrmse,accepted', [
    (True, 0.01, True),
    (True, 0.03, True),
    (True, 0.04, False),
    (False, 0.01, False),
])
def test_existing_error_threshold_and_finite_flag(monkeypatch, finite, nrmse, accepted):
    result = dict(finite=finite, nrmse=nrmse, max_abs=0.01, cosine=1.0)
    monkeypatch.setattr(qualifier, 'error', lambda *_: result)

    if accepted:
        assert qualifier.checked(None, None) == result
    else:
        with pytest.raises(AssertionError):
            qualifier.checked(None, None)


@pytest.mark.parametrize('relative_error,accepted', [(0.01, True), (0.04, False)])
def test_finite_tensor_comparisons(relative_error, accepted):
    expected = torch.tensor([1.0, 2.0, 3.0], device='cpu')
    actual = expected * (1 + relative_error)

    if accepted:
        result = qualifier.checked(actual, expected)
        assert result['finite'] is True
        assert result['nrmse'] == pytest.approx(relative_error, abs=1e-7)
    else:
        with pytest.raises(AssertionError):
            qualifier.checked(actual, expected)


def test_identical_zero_outputs_are_accepted():
    expected = torch.zeros(4, device='cpu')
    result = qualifier.checked(expected.clone(), expected)
    assert result['finite'] is True
    assert result['nrmse'] == result['max_abs'] == 0.0
    assert math.isfinite(result['cosine'])


def test_finite_tensors_with_overflowing_norms_are_rejected():
    actual = torch.full((4,), 2e20, dtype=torch.float32, device='cpu')
    expected = torch.full((4,), 1e20, dtype=torch.float32, device='cpu')
    result = qualifier.error(actual, expected)
    assert result['finite'] is True
    assert math.isnan(result['nrmse'])
    with pytest.raises(AssertionError):
        qualifier.checked(actual, expected)
