# SPDX-License-Identifier: Apache-2.0
"""Replay row ownership and reconstruction on CPU with dummy iHC arithmetic."""
from pathlib import Path
import ast
import unittest
import torch
from torch.nn import functional as F


def load():
    root = Path(__file__).resolve().parents[2]
    source = root/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/ihc_sp.py'
    tree = ast.parse(source.read_text())
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
    env = dict(torch=torch, F=F)
    exec(compile(tree, str(source), 'exec'), env)
    return env


class SequenceTest(unittest.TestCase):
    def test_rows(self):
        ops = load()
        for n in range(4096, 8193):
            spans = [ops['_slice'](n, rank) for rank in range(4)]
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[3][1], n)
            self.assertEqual(sum(e-s for s,e,w in spans), n)
            self.assertTrue(all(e-s==w and e==spans[i+1][0] for i,(s,e,w) in enumerate(spans[:3])))
            self.assertTrue(all(0 < e-s <= w == (n+3)//4 for s,e,w in spans))

    def test_pre_post(self):
        ops = load()
        def first(x, *args):
            return x.sum(1), x[:, :, 0]+2
        def second(y, x, g):
            return x + y[:,None,:]*g[:,:,None]
        ops.update(_pre=first, _post=second)
        for n in (0, 96, 4095, 4096, 4097, 4098, 4099, 6143, 6144, 6145, 6146, 6147, 8191, 8192, 8193):
            full = torch.arange(n*4*3,dtype=torch.float32).view(n,4,3)%13
            sharded = 6144 <= n <= 8192
            local = [full.clone() for _ in range(4)]
            for restore in (False, True):
                y,g = first(full)
                out = second(y,full,g)
                for rank in range(4):
                    calls=[]
                    def gather(value):
                        calls.append(1)
                        expected = y if len(calls)==1 else out
                        ref = expected.flatten(1)
                        if len(ref)%4:
                            ref = F.pad(ref,(0,0,0,(-n)%4))
                        self.assertTrue(torch.equal(value,ref.chunk(4)[rank]))
                        return ref
                    ops.update(get_tensor_model_parallel_rank=lambda:rank,sp_all_gather=gather)
                    z, gate = ops['pre'](local[rank], n, *([None]*6))
                    self.assertTrue(torch.equal(z,y))
                    self.assertEqual(len(gate),ops['_packed_rows'](n))
                    scale=full.new_empty(1)
                    fake=ops['_pre_fake'](local[rank],n,None,scale,None,1.,1.,1.)
                    self.assertEqual((z.shape,gate.shape),tuple(t.shape for t in fake))
                    expected=ops['_post_fake'](z,local[rank],gate,restore).shape
                    local[rank]=ops['post'](z,local[rank],gate,restore)
                    self.assertEqual(local[rank].shape,expected)
                    self.assertEqual(len(calls),int(sharded)*(1+int(restore)))
                    if restore or not sharded:
                        self.assertTrue(torch.equal(local[rank],out))
                if sharded and not restore:
                    self.assertTrue(torch.equal(torch.cat(local)[:n], out))
                    self.assertTrue(all(len(x)==(n+3)//4 for x in local))
                    self.assertFalse(torch.cat(local)[n:].count_nonzero())
                full=out

def test_tp4_expert_ownership(monkeypatch):
    from types import SimpleNamespace as NS
    from hcu_vllm_das.models.hy_v4_flash import ihc_sp as sp
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import (
        HYV4FlashAiterW4A8Method,
    )
    from hcu_vllm_das.models.hy_v4_flash.flash_ihc_backend import (
        _FlashHCPre, _FlashHCPost,
    )

    def hc():
        pre = object.__new__(_FlashHCPre)
        post = object.__new__(_FlashHCPost)
        torch.nn.Module.__init__(pre)
        torch.nn.Module.__init__(post)
        pre.hpc_op = post.hpc_op = None
        return NS(hc_pre=pre, hc_post=post)

    def fixture():
        layers = [NS(hc_attn_layer=hc(), hc_mlp_layer=hc(),
                     block_type="feedforward" if i==0 else "moe",
                     mlp=NS(experts=NS(routed_experts=NS(quant_method=object.__new__(HYV4FlashAiterW4A8Method)))))
                  for i in range(42)]
        layers[0].mlp = NS()
        model = NS(layers=layers, enable_ihc=True, config=NS(engram_layer_ids=[2,12,22,32]))
        par=NS(tensor_parallel_size=4, data_parallel_size=1, pipeline_parallel_size=1,
               prefill_context_parallel_size=1, decode_context_parallel_size=1,
               enable_expert_parallel=False, enable_dbo=False, enable_hc_sp=False)
        cfg = NS(quant_config=object(), parallel_config=par, additional_config={},
                 scheduler_config=NS(max_num_batched_tokens=8192),
                 attention_config=NS(hisparse_config={}),
                 offload_config=NS(uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0)),
                 compilation_config=NS(cache_dir="test-cache"))
        return model,cfg

    for scenario in ("ok","wrong-level","wrong-method","no-expert","missing-moe","peer-no","core-sp","offload","ep","custom"):
        model,cfg=fixture()
        if scenario=="custom":
            cfg.additional_config = custom = NS(compute_hash=lambda: "custom")
        if scenario=="wrong-method":
            model.layers[41].mlp.experts.routed_experts.quant_method=object()
        elif scenario=="wrong-level":
            runner = model.layers[41].mlp.experts
            runner.quant_method = runner.routed_experts.quant_method
            del runner.routed_experts
        elif scenario=="no-expert":
            model.layers[17].mlp = NS()
        elif scenario=="missing-moe":
            model.layers[6].block_type="feedforward"
        elif scenario=="core-sp":
            cfg.parallel_config.enable_hc_sp=True
        elif scenario=="offload":
            cfg.offload_config.uva.cpu_offload_gb=1
        elif scenario=="ep":
            cfg.parallel_config.enable_expert_parallel=True
        votes=[]
        def vote(tp, eligible, require_80_cu):
            votes.append((tp,eligible,require_80_cu))
            return eligible and scenario!="peer-no"
        monkeypatch.setattr(sp,"agree_tp4_fast_path",vote)
        sp.install(model,cfg)
        assert votes==[(4,scenario in ("ok","peer-no"),True)]
        active=scenario=="ok"
        if scenario=="custom":
            from hcu_vllm_das.models.hy_v4_flash import indexpool_tp, tp_policy

            monkeypatch.setattr(tp_policy, "agree_tp4_fast_path", vote)
            model.modules = lambda: []
            indexpool_tp.install(model, cfg)
            assert votes == [(4, False, True)] * 2
            assert cfg.additional_config is custom
            assert not any(getattr(l, "_sp_prefill", False) for l in model.layers)
            continue
        assert cfg.additional_config["_hcu_hyv4_sp_prefill_v3"] is active
        assert cfg.compilation_config.cache_dir.endswith("sp-prefill-v3-"+str(int(active)))
        from hcu_vllm_das.models.hy_v4_flash import indexpool_tp
        cfg.additional_config["hyv4_flash_share_indexpool"] = True
        indexers = [NS(_deepgemm_scorer=object(), use_mx_scales=False, num_heads=16,
                       ratio=4, group_budget=511, logits_budget=8192*2304) for _ in range(12)]
        assert indexpool_tp.eligible(indexers, cfg) is active
        for i,l in enumerate(model.layers):
            assert getattr(l, "_sp_prefill", False) is active
            for h in (l.hc_attn_layer, l.hc_mlp_layer):
                assert h.hc_pre._sp_prefill is active and h.hc_post._sp_prefill is active
            assert not l.hc_attn_layer.hc_post._sp_restore
            assert l.hc_mlp_layer.hc_post._sp_restore is (active and i in (0,10,20,30,41))
