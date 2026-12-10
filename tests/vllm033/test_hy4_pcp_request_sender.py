import pytest


pcp = pytest.importorskip("hcu_vllm_das.pcp_request_sender")


def test_bootstrap_publishes_complete_pcp_topology_over_http():
    from fastapi.testclient import TestClient

    server = pcp.PcpMooncakeBootstrapServer("127.0.0.1", 0)
    payload = dict(engine_id="engine", dp_rank=0, tp_rank=0, pp_rank=0,
                   tp_size=1, pp_size=1, pcp_size=2)
    addresses = ["tcp://127.0.0.1:4000", "tcp://127.0.0.1:4001"]
    with TestClient(server.app) as client:
        for rank, addr in enumerate(addresses):
            assert client.get("/query").status_code == 503
            response = client.post(
                "/register", json=dict(payload, pcp_rank=rank, addr=addr)
            )
            response.raise_for_status()
        response = client.get("/query")
        response.raise_for_status()
        entry = response.json()["0"]

    assert entry["engine_id"] == "engine"
    topology = pcp.parse_pcp_sender_topology(entry)
    assert topology is not None
    assert topology.worker_addr == {0: {0: addresses[0]}, 1: {0: addresses[1]}}


def test_transfer_id_owner_is_stable_and_in_range():
    owners = [pcp.pcp_sender_rank(f"xfer-{index}", 16) for index in range(128)]
    assert owners[:4] == [3, 12, 6, 14]
    assert all(0 <= owner < 16 for owner in owners)


def test_transfer_id_and_size_boundaries():
    with pytest.raises(ValueError, match="nonempty transfer_id"):
        pcp.pcp_sender_rank("", 16)
    with pytest.raises(ValueError, match="positive integer"):
        pcp.pcp_sender_rank("xfer", 0)
    with pytest.raises(ValueError, match="positive integer"):
        pcp.pcp_sender_rank("xfer", True)


def test_batch_is_partitioned_by_request_owner():
    class Meta:
        def __init__(self, transfer_id):
            self.transfer_id = transfer_id

    pull_metas = {str(index): Meta(f"xfer-{index}") for index in range(64)}
    groups = pcp.group_by_pcp_sender(pull_metas, 16)
    assert set(groups) <= set(range(16))
    assert {req_id for group in groups.values() for req_id in group} == set(pull_metas)
    for owner, group in groups.items():
        assert all(pcp.pcp_sender_rank(meta.transfer_id, 16) == owner
                   for meta in group.values())


def test_request_sender_topology_requires_every_virtual_rank_and_pp_stage():
    entry = {
        "pcp_request_sender": True,
        "pcp_size": 2,
        "tp_size": 2,
        "pp_size": 1,
        "worker_addr": {
            str(rank): {"0": f"tcp://127.0.0.1:{4000 + rank}"}
            for rank in range(4)
        },
    }
    topology = pcp.parse_pcp_sender_topology(entry)
    assert topology is not None
    assert topology.worker_addrs(1, [0, 1], 0, 1) == [
        "tcp://127.0.0.1:4001", "tcp://127.0.0.1:4003"
    ]

    del entry["worker_addr"]["3"]
    with pytest.raises(ValueError, match="incomplete PCP topology"):
        pcp.parse_pcp_sender_topology(entry)

    entry["worker_addr"]["3"] = {"0": "tcp://127.0.0.1:4003"}
    entry["enable_dsa_cache_layer_split"] = True
    with pytest.raises(ValueError, match="layer split"):
        pcp.parse_pcp_sender_topology(entry)
