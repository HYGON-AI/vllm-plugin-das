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
            retry = dict(payload, pcp_rank=rank, addr=addr)
            assert client.post("/register", json=retry).status_code == 200
            retry["addr"] = "tcp://127.0.0.1:9999"
            assert client.post("/register", json=retry).status_code == 400
        response = client.get("/query")
        response.raise_for_status()
        entry = response.json()["0"]

    assert entry["engine_id"] == "engine"
    assert "layerwise_protocol" not in entry
    assert "layerwise_block_layout" not in entry
    topology = pcp.parse_pcp_sender_topology(entry)
    assert topology is not None
    assert topology.worker_addr == {0: {0: addresses[0]}, 1: {0: addresses[1]}}


@pytest.mark.parametrize("routing", [False, True])
def test_layerwise_bootstrap_tracks_only_listening_senders(routing):
    from fastapi.testclient import TestClient

    server = pcp.PcpMooncakeBootstrapServer("127.0.0.1", 0)
    size = 16 if routing else 1
    with TestClient(server.app) as client:
        for rank in range(size):
            payload = dict(engine_id="engine", dp_rank=0, tp_rank=0, pp_rank=0,
                           tp_size=1, pp_size=1, pcp_size=size, pcp_rank=rank,
                           addr=f"tcp://127.0.0.1:{4000 + rank}",
                           pcp_request_sender=routing, layerwise_protocol=pcp.LAYERWISE_PROTOCOL,
                           layerwise_block_layout=[128, 2, True])
            if rank == 0:
                for invalid in (dict(layerwise_protocol="hy4-layerwise-grant-v1"),
                                dict(layerwise_block_layout=None), dict(layerwise_block_layout=[128, 0, True])):
                    assert client.post("/register", json=payload | invalid).status_code == 400
            client.post("/register", json=payload).raise_for_status()
        assert client.post("/register", json=dict(payload, layerwise_protocol=None)).status_code == 400
        for layout in ([128, 1, True], [128, 2, False]):
            assert client.post("/register", json=dict(payload, layerwise_block_layout=layout)).status_code == 400
        entry = client.get("/query").json()["0"]
    _, _, topology = pcp.parse_bootstrap_entry(entry)
    assert topology.layerwise_block_layout == (128, 2, True) and topology.pcp_size == size
    with pytest.raises(ValueError, match="layout"):
        pcp.parse_bootstrap_entry(dict(entry, layerwise_block_layout=[128, 2]))
    with pytest.raises(ValueError, match="protocol"):
        pcp.parse_bootstrap_entry(dict(entry, layerwise_protocol="unsupported"))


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
