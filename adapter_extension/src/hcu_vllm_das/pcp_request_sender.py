# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic PCP request-routing helpers for Mooncake."""

import hashlib
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
    EngineEntry,
    MooncakeBootstrapServer,
    RegisterWorkerPayload,
)

LAYERWISE_PROTOCOL = "hy4-layerwise-grant-v2"


def pcp_sender_rank(transfer_id: str, pcp_size: int) -> int:
    """Return the stable PCP owner for one P/D transfer ID."""
    if not isinstance(transfer_id, str) or not transfer_id:
        raise ValueError("PCP request routing requires a nonempty transfer_id")
    if type(pcp_size) is not int or pcp_size <= 0:
        raise ValueError("PCP size must be a positive integer")
    digest = hashlib.md5(transfer_id.encode(), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "big") % pcp_size


@dataclass(frozen=True)
class PcpSenderTopology:
    pcp_size: int
    tp_size: int
    pp_size: int
    # {virtual_tp_rank = tp_rank * pcp_size + pcp_rank: {pp_rank: address}}
    worker_addr: dict[int, dict[int, str]]
    # (tokens per kernel block, kernel blocks per logical block, replay last token)
    layerwise_block_layout: tuple[int, int, bool] | None = None

    def worker_addrs(
        self, pcp_rank: int, tp_ranks: list[int], pp_rank: int, pp_size: int
    ) -> list[str]:
        if type(pcp_rank) is not int or not 0 <= pcp_rank < self.pcp_size:
            raise ValueError(f"Invalid PCP sender rank: {pcp_rank}")
        if not tp_ranks:
            raise ValueError("Mooncake request has no paired producer TP ranks")
        stages = [pp_rank] if pp_size == self.pp_size else range(self.pp_size)
        addresses = []
        for tp_rank in tp_ranks:
            virtual_rank = tp_rank * self.pcp_size + pcp_rank
            pp_to_addr = self.worker_addr[virtual_rank]
            addresses.extend(pp_to_addr[stage] for stage in stages)
        if not addresses or any(not isinstance(addr, str) or not addr for addr in addresses):
            raise ValueError("Mooncake request has no complete producer addresses")
        return addresses


def _rank_map(raw: Any, size: int | None, label: str) -> dict[int, Any]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Mooncake {label} addresses must be a nonempty rank map")
    if size is None:
        size = len(raw)
    ranks = {int(rank): value for rank, value in raw.items()}
    if len(raw) != size or len(ranks) != size or any(r not in range(size) for r in ranks):
        raise ValueError(f"Mooncake incomplete {label} topology: {sorted(ranks)}")
    return ranks


def _worker_addrs(raw, virtual_size=None, pp_size=None):
    workers = _rank_map(raw, virtual_size, "PCP" if virtual_size is not None else "TP")
    for rank, pp_map in workers.items():
        stages = _rank_map(pp_map, pp_size, "PP")
        if any(not isinstance(addr, str) or not addr for addr in stages.values()):
            raise ValueError("Mooncake worker addresses must be nonempty strings")
        workers[rank] = stages
    return workers


def _layerwise_layout(protocol, layout) -> tuple[int, int, bool] | None:
    if protocol is None and layout is None:
        return None
    if protocol != LAYERWISE_PROTOCOL:
        raise ValueError("Missing or unknown Mooncake layerwise protocol")
    if (not isinstance(layout, (list, tuple)) or len(layout) != 3
            or any(type(n) is not int or n <= 0 for n in layout[:2])
            or type(layout[2]) is not bool):
        raise ValueError("Invalid Mooncake layerwise block layout")
    return tuple(layout)


def parse_pcp_sender_topology(entry: dict[str, Any]) -> PcpSenderTopology | None:
    """Validate a complete bootstrap snapshot before any RDMA request."""
    if entry.get("enable_dsa_cache_layer_split", False):
        raise ValueError("Mooncake PCP request routing cannot be combined with layer split")
    enabled = entry.get("pcp_request_sender", False)
    layout = _layerwise_layout(entry.get("layerwise_protocol"), entry.get("layerwise_block_layout"))
    if enabled is False and layout is None:
        return None
    if type(enabled) is not bool:
        raise ValueError("Mooncake pcp_request_sender must be boolean")
    sizes = [entry.get(key) for key in ("pcp_size", "tp_size", "pp_size")]
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Mooncake PCP/TP/PP sizes must be positive integers")
    pcp_size, tp_size, pp_size = sizes
    if layout and ((tp_size, pp_size) != (1, 1) or (not enabled and pcp_size != 1)):
        raise ValueError("Invalid Mooncake layerwise sender topology")
    workers = _worker_addrs(entry["worker_addr"], pcp_size * tp_size, pp_size)
    return PcpSenderTopology(pcp_size, tp_size, pp_size, workers, layout)


def parse_bootstrap_entry(entry):
    """Core registers dense TP ranks. Only opted-in producers use virtual ranks."""
    if not isinstance(entry, dict) or not isinstance(entry.get("engine_id"), str):
        raise ValueError("Invalid Mooncake bootstrap entry")
    topology = parse_pcp_sender_topology(entry)
    workers = topology.worker_addr if topology else _worker_addrs(entry["worker_addr"])
    return entry["engine_id"], workers, topology


class PcpRegisterWorkerPayload(RegisterWorkerPayload):
    pcp_rank: int
    pcp_size: int
    tp_size: int
    pp_size: int
    pcp_request_sender: bool = True
    layerwise_protocol: str | None = None
    layerwise_block_layout: tuple[int, int, bool] | None = None


@dataclass
class PcpEngineEntry(EngineEntry):
    pcp_size: int
    tp_size: int
    pp_size: int
    pcp_request_sender: bool = True
    layerwise_protocol: str | None = None
    layerwise_block_layout: tuple[int, int, bool] | None = None


class PcpMooncakeBootstrapServer(MooncakeBootstrapServer):
    """Bootstrap server that waits for every PCP replica registration."""

    def _register_routes(self):
        self.app.post("/register")(self.register_worker)
        self.app.get("/query", response_model=dict[int, PcpEngineEntry],
                     response_model_exclude_none=True)(self.query)

    async def register_worker(self, payload: PcpRegisterWorkerPayload):
        sizes = (payload.pcp_size, payload.tp_size, payload.pp_size)
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise HTTPException(400, "Mooncake PCP/TP/PP sizes must be positive")
        if not 0 <= payload.pcp_rank < payload.pcp_size:
            raise HTTPException(400, "Mooncake PCP rank is out of range")
        if not 0 <= payload.tp_rank < payload.tp_size:
            raise HTTPException(400, "Mooncake TP rank is out of range")
        if not 0 <= payload.pp_rank < payload.pp_size or not payload.addr:
            raise HTTPException(400, "Mooncake PP rank or address is invalid")
        try:
            layout = _layerwise_layout(payload.layerwise_protocol, payload.layerwise_block_layout)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        entry = self.workers.get(payload.dp_rank)
        if entry is None:
            entry = PcpEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                pcp_size=payload.pcp_size,
                tp_size=payload.tp_size,
                pp_size=payload.pp_size,
                pcp_request_sender=payload.pcp_request_sender,
                layerwise_protocol=payload.layerwise_protocol,
                layerwise_block_layout=layout,
            )
            self.workers[payload.dp_rank] = entry
        if entry.engine_id != payload.engine_id:
            raise HTTPException(400, "Mooncake engine ID mismatch for DP rank")
        if (entry.pcp_size, entry.tp_size, entry.pp_size) != sizes:
            raise HTTPException(400, "Mooncake PCP/TP/PP topology mismatch")
        if (entry.pcp_request_sender != payload.pcp_request_sender
                or entry.layerwise_block_layout != layout):
            raise HTTPException(400, "Mooncake sender protocol mismatch")
        virtual_rank = payload.tp_rank * payload.pcp_size + payload.pcp_rank
        pp_to_addr = entry.worker_addr.setdefault(virtual_rank, {})
        # A timed-out POST may already have registered this exact endpoint.
        if payload.pp_rank in pp_to_addr and pp_to_addr[payload.pp_rank] != payload.addr:
            raise HTTPException(400, "Mooncake PCP worker is already registered")
        pp_to_addr[payload.pp_rank] = payload.addr
        return {"status": "ok"}

    async def query(self) -> dict[int, PcpEngineEntry]:
        if not self.workers:
            raise HTTPException(503, "Mooncake PCP workers are not registered yet")
        for entry in self.workers.values():
            try:
                parse_pcp_sender_topology(vars(entry))
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(503, "Mooncake PCP topology is incomplete") from exc
        return self.workers
