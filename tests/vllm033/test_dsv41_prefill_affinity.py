# SPDX-License-Identifier: Apache-2.0
"""CPU-only PCP8 affinity tests with fake sysfs and no real pinning."""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from hcu_vllm_das.dsv41 import prefill_affinity as affinity, prefill_defaults


def test_topology_in_device_order(monkeypatch):
    files = {}
    monkeypatch.setattr(affinity.Path, "read_text", lambda path: files[path])
    tmp_path = affinity.Path("fake")
    lines = []
    for index in reversed(range(8)):
        bus = f"0000:a{index}:00.0"
        lines.append(f"HCU[{index}] : PCI Bus: {bus}")
        path = tmp_path / "bus/pci/devices" / bus
        files[path / "numa_node"] = str(index % 4)
    for node in range(4):
        path = tmp_path / "devices/system/node" / f"node{node}"
        n = 16 * node
        files[path / "cpulist"] = f"{n}-{n+5},{n+8},{n+9}\n"
    mapping = affinity.cpu_map("\n".join(lines), tmp_path)
    assert mapping[0] == [0, 2, 4, 8]
    assert mapping[4] == [1, 3, 5, 9]
    assert mapping[1] == [16, 18, 20, 24]
    for bad in (lines[:-1], lines + lines[:1], lines[1:] + lines[1:2]):
        with pytest.raises(ValueError):
            affinity.cpu_map("\n".join(bad), tmp_path)
    files[tmp_path / "bus/pci/devices/0000:a1:00.0/numa_node"] = "-1"
    with pytest.raises(ValueError):
        affinity.cpu_map("\n".join(lines), tmp_path)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(prefill_defaults, "use_prefill_kernels",
                        lambda cfg: cfg.kv_transfer_config.kv_role == "kv_producer")
    cfg = NS(parallel_config=NS(),
             kv_transfer_config=NS(kv_role="kv_producer"))
    mapping = [list(range(i * 8, i * 8 + 8)) for i in range(8)]
    monkeypatch.setenv(affinity._ENV, json.dumps(mapping))
    monkeypatch.setattr(affinity.os, "sched_getaffinity", lambda pid: set(range(17, 26)), raising=False)
    setter = Mock()
    monkeypatch.setattr(affinity.os, "sched_setaffinity", setter, raising=False)
    return NS(vllm_config=cfg, device=NS(index=2, type="cuda")), setter


def test_thread_only_intersects_inherited_mask(runner):
    obj, setter = runner
    affinity.bind_runner(obj)
    setter.assert_called_once_with(0, set(range(17, 24)))
    setter.side_effect = PermissionError
    affinity.bind_runner(obj)


@pytest.mark.parametrize("value", [None, "", "[]", "{}", "oops", "null",
                                   json.dumps([[True]] * 8), json.dumps([[-1]] * 8)])
def test_no_map_or_invalid_map(runner, value, monkeypatch):
    obj, setter = runner
    if value is None:
        monkeypatch.delenv(affinity._ENV)
    else:
        monkeypatch.setenv(affinity._ENV, value)
    affinity.bind_runner(obj)
    setter.assert_not_called()


def test_small_pool_non_producer_and_explicit_binding(runner):
    obj, setter = runner
    obj.device.index = 3
    affinity.bind_runner(obj)
    obj.device.index = 2
    obj.vllm_config.parallel_config.numa_bind = True
    affinity.bind_runner(obj)
    obj.vllm_config.parallel_config.numa_bind = False
    obj.vllm_config.parallel_config.rank = 0
    affinity.bind_runner(obj)
    obj.vllm_config.parallel_config.rank = 2
    obj.vllm_config.parallel_config.distributed_executor_backend = "ray"
    affinity.bind_runner(obj)
    obj.vllm_config.parallel_config.distributed_executor_backend = "mp"
    obj.vllm_config.kv_transfer_config.kv_role = "kv_consumer"
    affinity.bind_runner(obj)
    setter.assert_not_called()
