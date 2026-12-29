# SPDX-License-Identifier: Apache-2.0
"""DSpark and Engram installation diagnostics without a device or Core."""
import logging

import pytest

from hcu_vllm_das import dspark_graph, v41_engram_edp


@pytest.mark.parametrize("module,install,message", [
    (v41_engram_edp, v41_engram_edp.install_engram_edp_guard,
     "HCU DSV41: Engram EDP independent-group guard installed"),
    (dspark_graph, dspark_graph.install_dspark_graph_support,
     "HCU DSV41: DSpark FULL-graph bridge installed"),
], ids=["engram-edp", "dspark-graph"])
@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG], ids=["info", "debug"])
def test_install_success_is_debug_only(monkeypatch, caplog, capsys, module, install, message, level):
    monkeypatch.setattr(module, "_installed", False)
    monkeypatch.setattr(module, "_failure", None)
    if module is v41_engram_edp:
        monkeypatch.delenv(module._FLAG, raising=False)
        monkeypatch.setattr(module, "_is_hcu", lambda: True)
        monkeypatch.setattr(module, "_parallel_state", None)
        monkeypatch.setattr(module, "_import_module", lambda name: object())
        monkeypatch.setattr(module, "_install_wrapper", lambda state: None)
    else:
        monkeypatch.setattr(module, "_patch_loader", lambda: None)
        monkeypatch.setattr(module, "_patch_draft_context", lambda: None)

    with caplog.at_level(level, logger=module.__name__):
        install()
        install()
    assert module._installed
    output = capsys.readouterr()
    assert not output.out
    if level == logging.INFO:
        assert not output.err
    expected = [(module.__name__, logging.DEBUG, message)] if level == logging.DEBUG else []
    assert [row for row in caplog.record_tuples if row[0] == module.__name__] == expected
