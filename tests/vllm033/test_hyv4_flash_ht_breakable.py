# SPDX-License-Identifier: Apache-2.0
"""Respect the effective Core graph mode, including automatic decisions."""

from unittest.mock import Mock

import pytest

from hcu_vllm_das.models.hy_v4_flash import ht_config_compat as ht


@pytest.mark.parametrize("value,enabled", [(None, False), ("0", False), (None, True), ("1", True)])
@pytest.mark.parametrize("producer", [True, False])
def test_ht_graph_decision(monkeypatch, value, enabled, producer):
    if value is None:
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", value)
    monkeypatch.setattr(ht, "check_health", lambda: None)
    monkeypatch.setattr(ht.admission, "requested", lambda _: producer)
    bind = Mock()
    monkeypatch.setattr(ht.admission, "bind_config", bind)
    decision, _ = ht._methods(lambda _: enabled, lambda _: None, "PIECEWISE")
    config = object()
    if producer and enabled:
        with pytest.raises(ValueError, match="breakable graphs off"):
            decision(config)
    else:
        assert decision(config) is enabled
    if producer and not enabled:
        bind.assert_called_once_with(config)
    else:
        bind.assert_not_called()
