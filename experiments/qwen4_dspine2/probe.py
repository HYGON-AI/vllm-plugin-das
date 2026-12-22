import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open

from dspine_local.model import Qwen4DSpine2DraftModel
from prepare import draft_path

root = Path(os.environ["TARGET_MODEL"])
draft = draft_path()


def vocab():
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    vals = []
    for name in ["model.language_model.embed_tokens.weight", "lm_head.weight"]:
        with safe_open(root / index[name], framework="pt") as f:
            x = f.get_tensor(name)
            print(name, x.shape, x.dtype, flush=True)
            assert (
                x.dtype == torch.bfloat16
                and x.shape[1] == 2048
                and x.shape[0] >= 248320
            )
            vals.append(x[:248320].cuda())
    return vals


def get_inputs(bs, n):
    def rand(*s):
        return torch.randn(*s, device="cuda", dtype=torch.bfloat16) * 0.1

    ids = torch.arange(bs, device="cuda")
    k = (23, 27, 31, 35, 39)
    g = (34, 38)
    return {
        "anc_tok": ids + 1024,
        "anc_pos": ids * 0 + n,
        "valid_prev": ids >= 0,
        "h_prev": rand(bs, 2048),
        "aux_prev": rand(bs, 5, 2048),
        "qsa_k_pools": {i: rand(n, 2, 256) for i in k},
        "qsa_v_pools": {i: rand(n, 2, 256) for i in k},
        "qsa_sel_slots": {
            i: torch.arange(2048, device="cuda", dtype=torch.int32)
            .repeat(bs, 1)
            .clamp_max(n - 1)
            for i in k
        },
        "qsa_sel_cnts": {
            i: torch.full((bs,), n, dtype=torch.int32, device="cuda") for i in k
        },
        "gdn_ssm_pools": {i: rand(bs, 32, 128, 128) for i in g},
        "gdn_mamba_slots": ids.int(),
        "gdn_bnd_x": {i: rand(bs, 3, 2048) for i in g},
        "gdn_bnd_valid": torch.ones(bs, 3, device="cuda", dtype=torch.bool),
    }


@torch.inference_mode()
def run():
    torch.manual_seed(123)
    print(time.ctime(), torch.cuda.get_device_properties(0))
    emb, head = vocab()
    print("Loading", time.ctime())
    model = Qwen4DSpine2DraftModel.from_pretrained(draft)
    print("weights", len(model._raw_state))
    model.bind_target_vocab_and_pack(emb, head, use_fp8=False, max_bs=8)
    print("packed", time.ctime(), model.use_fp8)
    for b in [1, 4, 8]:
        z = get_inputs(b, 2048)

        def f(z=z):
            return model.forward_draft_step(**z)[0]

        ref = f().clone()
        torch.cuda.synchronize()
        print("first", b, ref.tolist(), time.ctime())
        assert ref.shape == (b, 7) and (ref >= 0).all() and (ref < 248320).all()
        for _ in range(3):
            f()
        cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cap):
            y = f()
        cap.replay()
        assert torch.equal(y, ref)
        z["anc_tok"].add_(128)
        cap.replay()
        changed = y.clone()
        assert torch.equal(changed, f()) and not torch.equal(changed, ref)
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(20):
                cap.replay()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 50)
        print("draft-only graph ms", b, sorted(times)[2], time.ctime())


if __name__ == "__main__":
    run()
