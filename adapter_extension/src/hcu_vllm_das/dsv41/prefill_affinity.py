# SPDX-License-Identifier: Apache-2.0
"""Generate a visible-device CPU map at launch and apply it on the runner thread."""
import json
import logging
import os
from pathlib import Path
import re

_ENV = "HCU_DSV41_PREFILL_CPU_MAP"
_LOG = logging.getLogger("vllm." + __name__)


def _cpus(spec):
    cpus = []
    for part in spec.strip().split(","):
        start, _, end = part.partition("-")
        cpus.extend(range(int(start), int(end or start) + 1))
    return cpus


def cpu_map(report, root=Path("/sys")):
    """For an unmasked eight-device host, split each NUMA pool among its GPUs."""
    matches = re.findall(r"HCU\[(\d+)\].*?PCI Bus:\s*([\da-fA-F:.]+)", report)
    buses = {int(i): bus.lower() for i, bus in matches}
    if len(matches) != 8 or set(buses) != set(range(8)) or len(set(buses.values())) != 8:
        raise ValueError("expected eight unique HCU PCI addresses")
    nodes = [int((root / "bus/pci/devices" / buses[i] / "numa_node").read_text())
             for i in range(8)]
    if min(nodes) < 0:
        raise ValueError("unknown GPU NUMA locality")
    result = []
    for index, node in enumerate(nodes):
        path = root / "devices/system/node" / f"node{node}" / "cpulist"
        cpus = _cpus(path.read_text())
        result.append(cpus[nodes[:index].count(node)::nodes.count(node)])
    return result


def bind_runner(runner):
    """Only narrow the current thread's mask. No management CLI on workers."""
    raw = os.getenv(_ENV)
    if not raw or not hasattr(os, "sched_setaffinity"):
        return
    from .prefill_defaults import use_prefill_kernels

    cfg = getattr(runner, "vllm_config", None)
    if cfg is None or not use_prefill_kernels(cfg) or getattr(cfg.parallel_config, "numa_bind", False):
        return
    index = runner.device.index
    if (runner.device.type != "cuda" or index is None or not 0 <= index < 8
            or getattr(cfg.parallel_config, "distributed_executor_backend", None) == "ray"
            or getattr(cfg.parallel_config, "rank", index) != index):
        # Per-process remapping (e.g. every worker sees only device 0) is
        # ambiguous. Do not pin all ranks to the same pool.
        return
    try:
        mapping = json.loads(raw)
        if (type(mapping) is not list or len(mapping) != 8
                or any(type(pool) is not list or any(type(i) is not int or i < 0 for i in pool)
                       for pool in mapping)):
            raise ValueError("expected eight lists of CPU indices")
        chosen = os.sched_getaffinity(0).intersection(mapping[index])
        if len(chosen) < 4:
            _LOG.warning("Skipping PCP8 affinity on device %d: fewer than four allowed CPUs", index)
            return
        os.sched_setaffinity(0, chosen)
        _LOG.info("PCP8 model thread on device %d uses CPUs %s", index, sorted(chosen))
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        _LOG.warning("Skipping PCP8 CPU affinity on device %d: %s", index, exc)


if __name__ == "__main__":
    import sys

    # Read hy-smi --showbus from stdin on the host, before the service starts.
    print(json.dumps(cpu_map(sys.stdin.read())))
