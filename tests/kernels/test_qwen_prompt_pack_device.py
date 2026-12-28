# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.mark.hcu
@torch.inference_mode()
def test_prompt_pack_cache_miss_uses_live_lengths():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires HCU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")

    from vllm_hcu.gfx936_fusions.attention.prompt_pack import _PromptPack

    class BinaryUnavailable(RuntimeError):
        pass

    class Missing:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise BinaryUnavailable("_pack")
            return launch

    lengths = torch.tensor([3, 65, 129], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 2, 7, 136], dtype=torch.int32, device="cuda")
    table = torch.tensor([[5, 0, 0], [3, 2, 0], [0, 4, 1]], dtype=torch.int32, device="cuda")
    cache = torch.randn(6, 2, 2, 64, 256, device="cuda").to(torch.float8_e5m2)
    k, v = cache.unbind(1)
    ck, cq = torch.empty((2, 4), device="cuda", dtype=torch.int32)
    out = torch.full((2, 256, 2, 256), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch = _PromptPack(Missing(), BinaryUnavailable)[(17, 2, 3)]
    args = (k.view(torch.uint8), v.view(torch.uint8), lengths, table, cu, *out.unbind(), ck, cq)
    strides = (*[k.stride(i) for i in range(3) for _ in range(2)], 3, 8, 4)
    with pytest.raises(BinaryUnavailable):
        launch(*args, 1, 3, *strides, num_warps=4)
    launch(*args, 0, 3, *strides, num_warps=4)
    assert ck.tolist() == [0, 3, 68, 197]
    assert torch.equal(cq, cu)
    for actual, source in zip(out, (k, v)):
        pages = source.float()[table.long()].transpose(2, 3).flatten(1, 2)
        expected = torch.cat([pages[i, :n] for i, n in enumerate([3, 65, 129])])
        torch.testing.assert_close(actual[:197].float(), expected, atol=0, rtol=0)
        assert actual[197:].isnan().all()
