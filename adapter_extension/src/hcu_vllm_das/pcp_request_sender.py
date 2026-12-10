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


def pcp_sender_rank(transfer_id: str, pcp_size: int) -> int:
    """Return the stable PCP owner for one P/D transfer ID."""
    if not isinstance(transfer_id, str) or not transfer_id:
        raise ValueError("PCP request routing requires a nonempty transfer_id")
    if type(pcp_size) is not int or pcp_size <= 0:
        raise ValueError("PCP size must be a positive integer")
    digest = hashlib.md5(transfer_id.encode(), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "big") % pcp_size


def group_by_pcp_sender(pull_metas: dict, pcp_size: int) -> dict[int, dict]:
    """Partition a receive batch without changing request ownership."""
    groups: dict[int, dict] = {}
    for req_id, pull_meta in pull_metas.items():
        owner = pcp_sender_rank(pull_meta.transfer_id, pcp_size)
        groups.setdefault(owner, {})[req_id] = pull_meta
    return groups


@dataclass(frozen=True)
class PcpSenderTopology:
    pcp_size: int
    tp_size: int
    pp_size: int
    # {virtual_tp_rank = tp_rank * pcp_size + pcp_rank: {pp_rank: address}}
    worker_addr: dict[int, dict[int, str]]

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


def _rank_map(raw: Any, expected: set[int], label: str) -> dict[int, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Mooncake {label} addresses must be a rank map")
    try:
        result = {int(rank): value for rank, value in raw.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mooncake {label} ranks must be integers") from exc
    if set(result) != expected or len(result) != len(raw):
        raise ValueError(f"Mooncake incomplete {label} topology: {sorted(result)}")
    return result


def parse_pcp_sender_topology(entry: dict[str, Any]) -> PcpSenderTopology | None:
    """Validate a complete bootstrap snapshot before any RDMA request."""
    enabled = entry.get("pcp_request_sender", False)
    if enabled is False:
        return None
    if enabled is not True:
        raise ValueError("Mooncake pcp_request_sender must be boolean")
    if entry.get("enable_dsa_cache_layer_split", False):
        raise ValueError(
            "Mooncake PCP request routing cannot be combined with layer split"
        )
    sizes = {name: entry.get(name) for name in ("pcp_size", "tp_size", "pp_size")}
    if any(type(value) is not int or value <= 0 for value in sizes.values()):
        raise ValueError("Mooncake PCP/TP/PP sizes must be positive integers")
    pcp_size, tp_size, pp_size = (
        sizes["pcp_size"], sizes["tp_size"], sizes["pp_size"]
    )
    virtual_size = pcp_size * tp_size
    workers = _rank_map(entry.get("worker_addr"), set(range(virtual_size)), "PCP")
    normalized: dict[int, dict[int, str]] = {}
    for virtual_rank, pp_map in workers.items():
        stages = _rank_map(pp_map, set(range(pp_size)), "PP")
        if any(not isinstance(addr, str) or not addr for addr in stages.values()):
            raise ValueError("Mooncake worker addresses must be nonempty strings")
        normalized[virtual_rank] = stages
    return PcpSenderTopology(pcp_size, tp_size, pp_size, normalized)


class PcpRegisterWorkerPayload(RegisterWorkerPayload):
    pcp_rank: int
    pcp_size: int
    tp_size: int
    pp_size: int
    pcp_request_sender: bool = True


@dataclass
class PcpEngineEntry(EngineEntry):
    pcp_size: int
    tp_size: int
    pp_size: int
    pcp_request_sender: bool = True


class PcpMooncakeBootstrapServer(MooncakeBootstrapServer):
    """Bootstrap server that waits for every PCP replica registration."""

    def _register_routes(self):
        self.app.post("/register")(self.register_worker)
        self.app.get("/query", response_model=dict[int, PcpEngineEntry])(self.query)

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
        entry = self.workers.get(payload.dp_rank)
        if entry is None:
            entry = PcpEngineEntry(
                engine_id=payload.engine_id,
                worker_addr={},
                pcp_size=payload.pcp_size,
                tp_size=payload.tp_size,
                pp_size=payload.pp_size,
            )
            self.workers[payload.dp_rank] = entry
        if entry.engine_id != payload.engine_id:
            raise HTTPException(400, "Mooncake engine ID mismatch for DP rank")
        if (entry.pcp_size, entry.tp_size, entry.pp_size) != sizes:
            raise HTTPException(400, "Mooncake PCP/TP/PP topology mismatch")
        virtual_rank = payload.tp_rank * payload.pcp_size + payload.pcp_rank
        pp_to_addr = entry.worker_addr.setdefault(virtual_rank, {})
        if payload.pp_rank in pp_to_addr:
            raise HTTPException(400, "Mooncake PCP worker is already registered")
        pp_to_addr[payload.pp_rank] = payload.addr
        return {"status": "ok"}

    async def query(self) -> dict[int, PcpEngineEntry]:
        if not self.workers:
            raise HTTPException(503, "Mooncake PCP workers are not registered yet")
        for entry in self.workers.values():
            try:
                parse_pcp_sender_topology({
                    "pcp_request_sender": entry.pcp_request_sender,
                    "pcp_size": entry.pcp_size,
                    "tp_size": entry.tp_size,
                    "pp_size": entry.pp_size,
                    "worker_addr": entry.worker_addr,
                })
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(503, "Mooncake PCP topology is incomplete") from exc
        return self.workers
