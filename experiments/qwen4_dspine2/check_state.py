"""Exercise target handoff across changing request rows, partial accepts and page boundaries."""

from types import SimpleNamespace as NS

import torch

from dbridge import AUX, GDN, QSA, DSpine2

D = "cuda"


def ar(n):
    return torch.arange(n, device=D)


def ids(x):
    return torch.tensor(x, dtype=torch.int32, device=D)


def rep(x):
    return x[:, None].repeat(1, 2048).bfloat16()


@torch.inference_mode()
def test():
    o = object.__new__(DSpine2)
    o.device = D
    mat = rep(ar(26))
    o.taps = {i: mat + i for i in AUX + GDN}
    o.history = {i: rep(ar(12) + 100 + i).reshape(4, 3, -1) for i in GDN}
    o.rs = NS(num_computed_tokens=NS(gpu=ids([3, 3073, 75, 129])))
    qtab = torch.stack([ar(4) + 4 * r for r in range(4)]).int()
    gtab = torch.stack([ar(8) + 8 * r for r in range(4)]).int()
    o.runner = NS(block_tables=NS(input_block_tables=[qtab, gtab]))
    o.group = {"g": 1, "q": 0}
    state = ar(32).bfloat16()[:, None, None, None].expand(32, 32, 128, 128)
    o.gdn = {i: NS(prefix="g", kv_cache=(None, state)) for i in GDN}
    qcache = torch.empty((16, 1024, 2, 512), device=D, dtype=torch.bfloat16)
    raw = ar(2051).repeat(26, 1).int()
    o.qsa = {
        i: NS(layer_name="q", kv_cache=qcache, topk_indices_buffer=raw) for i in QSA
    }
    batch = NS(
        num_reqs=4,
        query_start_loc=ids([0, 8, 16, 19, 26]),
        idx_mapping=ids([1, 3, 0, 2]),
    )
    z = o.prepare(batch, mat, ids([1, 2, 1, 7]), ids([7, 6, 0, 0]), ar(4)[:, None] + 60)
    assert z["anc_tok"].tolist() == [61, 63, 60, 62]
    assert z["anc_pos"].tolist() == [3073, 129, 3, 75]
    assert z["h_prev"][:, 0].tolist() == [0, 9, 18, 25]
    for j, i in enumerate(AUX):
        assert (z["aux_prev"][:, j, 0] - i).tolist() == [0, 9, 18, 25]
    for i in GDN:
        assert (z["gdn_bnd_x"][i][:, :, 0].float() - i).tolist() == [
            [104, 105, 0],
            [111, 8, 9],
            [16, 17, 18],
            [23, 24, 25],
        ]
        assert z["gdn_ssm_pools"][i][:, 0, 0, 0].tolist() == [0, 9, 16, 30]
    for i in QSA:
        assert z["qsa_sel_cnts"][i].tolist() == [2048, 129, 3, 75]
        assert z["qsa_sel_slots"][i][0].tolist() == list(range(1536)) + list(
            range(2561, 3073)
        )
        assert z["qsa_sel_slots"][i][1, :130].tolist() == list(
            range(4096, 4096 + 129)
        ) + [-1]
    for i in QSA:
        o.qsa[i].kv_cache = qcache.transpose(1, 2).contiguous()
    z2 = o.prepare(
        batch, mat, ids([1, 2, 1, 7]), ids([7, 6, 0, 0]), ar(4)[:, None] + 60
    )
    for i in QSA:
        assert z2["qsa_k_pools"][i].shape == (16, 2, 1024, 256)
        assert z2["qsa_v_pools"][i].data_ptr() == z2["qsa_k_pools"][i].data_ptr() + 512
        assert torch.equal(z2["qsa_sel_slots"][i], z["qsa_sel_slots"][i])
    print(
        "PASS QSA/aux/GDN: mixed prefill+decode, batch reorder, acceptance 1/2/7, dense and sparse selection"
    )


if __name__ == "__main__":
    test()
