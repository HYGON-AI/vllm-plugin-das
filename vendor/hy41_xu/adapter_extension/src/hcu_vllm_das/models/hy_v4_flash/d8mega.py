# SPDX-License-Identifier: Apache-2.0
"""Profile-gated EP8 W4A8 direct execution. Never mutate the reference weights."""
import os,torch
from vllm.distributed import get_ep_group
from ...moe.dsv41_megamoe import _layer_buffer
from ...moe.dsv41_w4a8_megamoe import pack_ct_hipc
from .fused_dispatch import prepare_dispatch_inputs

class D8Mega:
    def __init__(self,method,layer):
        import deepgemm.mega as mega
        from deepgemm.mega import _C
        ep=get_ep_group()
        if (method._ranks,method._local,method._capacity,method.moe.experts_per_token)!=(8,64,128,16):
            raise ValueError("expected EP8, 64 local experts, capacity 128, top16")
        assert hasattr(_C,'hy41_prepare_mapped') and '/workspace/d102/dg102/' in _C.__file__ and ep.world_size==8 and ep.rank_in_group==method.moe.moe_parallel_config.ep_rank
        assert mega.w4a8_mls_enabled_for_config(512,128,16,1536,1536,8)
        assert getattr(_C,'hy41_combined_checks94',False)
        assert getattr(_C,'hy41_lds97',False) and os.environ['DG_HY41_EP8_TAIL']=='8'
        assert getattr(_C,'hy41_wire102',False)
        assert os.environ['DG_W4A8_MLS_DECODE']=='2' and os.environ['DG_HY41_EP8_DIRECT']=='1'
        assert os.environ['DG_HY41_EP8_COOP_A']=='1' and os.environ.get('DG_W4A8_MLS_FORCE_GENERIC','0')=='0'
        self.mega=mega
        raw1,raw2=layer.w13_weight_packed,layer.w2_weight_packed
        assert raw1.shape==(64,3072,192) and raw2.shape==(64,1536,192)
        assert raw1.dtype==raw2.dtype==torch.int32
        with torch.inference_mode(False),torch.no_grad():
            # The reference packer modifies its input; hand it independent tensors.
            p1=pack_ct_hipc(mega.tile256_gate_up(raw1.detach()))
            p2=pack_ct_hipc(raw2.detach().clone())
            s1=mega.tile256_gate_up(layer.w13_weight_scale.detach().squeeze(-1)).contiguous()
            s2=layer.w2_weight_scale.detach().squeeze(-1).clone().contiguous()
            a,sa,b,sb=_C.w4a8_mls_repack_weights(p1,s1,p2,s2)
            assert a.ndim==b.ndim==5
            self.a,self.b=(a,sa),(b,sb)
        with _layer_buffer(ep,mega,raw1.device,method.moe,128,"w4a8") as buf:
            assert getattr(buf,'_w4a8_mls',None) is not None
            self.buffer=buf
        self.logged=False
        self._capture_sizes=set()

    def run(self,x,ids,weights,prepared=False,wire=None):
        # All ranks call both stages in the same order, including empty DP inputs.
        n=x.shape[0]
        if x.shape!=(n,1536) or n>128 or ids.shape!=(n,16) or weights.shape!=ids.shape:
            raise ValueError("invalid DP8 routed inputs")
        if (x.dtype,ids.dtype,weights.dtype)!=(torch.bfloat16,torch.int64,torch.float32):
            raise ValueError("unexpected routed dtype")
        if n and not prepared and wire is None:
            x,weights=prepare_dispatch_inputs(x.contiguous(),weights.contiguous(),ids.contiguous())
        out=torch.empty_like(x,memory_format=torch.contiguous_format)
        x=x.contiguous()
        ids=ids.contiguous()
        weights=weights.contiguous()
        if wire is not None and n:
            active,plan=wire
            if not (active.ndim==2 and active.shape[0]>=n and active.shape[1]==1
                    and active.dtype==torch.bool and plan.shape==(512,) and plan.dtype==torch.int64
                    and x.is_cuda and all(t.device==x.device for t in (ids,weights,active,plan))):
                raise ValueError("invalid EP8 mapped dispatch geometry")
            # The same-stream preparation initializes both words before the mapped kernel.
            checks=torch.empty(2,dtype=torch.int32,device=x.device)
            self.buffer._w4a8_mls.preprocess_mapped(
                x,ids,weights,n,active.contiguous(),plan.contiguous(),checks)
            torch._assert_async(checks[0],"D94 invalid expert ID or nonfinite input/weight")
            if n==12 and 12 not in self._capture_sizes and torch.cuda.is_current_stream_capturing():
                self._capture_sizes.add(12)
                print('D102_CAPTURE_M12_WIRE8',flush=True)
            if n in (48,54) and n not in self._capture_sizes and torch.cuda.is_current_stream_capturing():
                self._capture_sizes.add(n)
                print('D8_WIRE_CAPTURE',n,flush=True)
        else:
            self.mega.mega_moe_preprocess(x,ids,weights,self.buffer,n,mode='w4a8')
        self.mega.fp8_mega_moe(out,self.a,self.b,self.buffer,mode='w4a8',activation_clamp=10.,fast_math=True)
        return out

    def verify(self,ref,plan=None):
        # Dedicated, untimed deterministic probe. Use real checkpoint scales, IDs
        # spanning all ranks, and compare after actual low-latency dispatch/combine.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("unverified MegaMoE called inside graph capture")
        ep=get_ep_group()
        device=self.a[0].device
        generator=torch.Generator(device=device).manual_seed(8129+ep.rank_in_group)
        x=torch.randn((48,1536),device=device,dtype=torch.bfloat16,generator=generator)
        scores=torch.randn((48,512),device=device,generator=generator)
        scores,ids=scores.topk(16)
        weights=scores.softmax(-1).contiguous()
        ids=ids.long().contiguous()
        torch.cuda.synchronize()
        y=ref(x,ids,weights).clone()
        torch.cuda.synchronize()
        z=self.run(x,ids,weights)
        torch.cuda.synchronize()
        target=y.float().flatten()
        trial=z.float().flatten()
        err=(target-trial).norm()/target.norm().clamp_min(1e-8)
        cos=torch.nn.functional.cosine_similarity(target,trial,dim=0)
        metrics=torch.stack([err,1.-cos,(target-trial).abs().max()])
        torch.distributed.all_reduce(metrics,op=torch.distributed.ReduceOp.MAX,group=ep.device_group)
        err,one_minus,mx=metrics.tolist()
        print('HY41_COMPARE',ep.rank_in_group,err,1-one_minus,mx,flush=True)
        if not (err<=0.01 and one_minus<=0.00005 and mx>=0 and mx<float('inf')):
            raise RuntimeError("real checkpoint MegaMoE versus DeepEP error exceeds the numerical gate")
        if plan is not None:
            # Run a second, identical set of physical routes via the logical
            # IDs of the static placement. No changed inputs to the reference.
            logical=plan.argsort()[ids].contiguous()
            active=torch.ones((x.shape[0],1),dtype=torch.bool,device=device)
            w=self.run(x,logical,weights,wire=(active,plan))
            ok=torch.tensor(int(torch.equal(w,z)),device=device,dtype=torch.int32)
            torch.distributed.all_reduce(ok,op=torch.distributed.ReduceOp.MIN,group=ep.device_group)
            if not ok.item():raise RuntimeError('EP8 mapped preprocess changed the expert output')
            print('D8_WIRE_EXACT rank',ep.rank_in_group,flush=True)
        if plan is not None:
            assert os.environ.get('DG_HY41_EP8_TAIL')=='8' and os.environ.get('DG_HY41_EP8_COOP_A')=='1'
            # Preserve all V20 checks, then compare the mapped output with
            # identical physical inputs to the native V20 kernel in this build.
            torch.cuda.synchronize()
            try:
                os.environ['DG_HY41_EP8_COOP_A']='0'
                baseline=self.run(x,logical,weights,wire=(active,plan))
                torch.cuda.synchronize()
            finally:
                os.environ['DG_HY41_EP8_COOP_A']='1'
            equal=torch.tensor(int(torch.equal(baseline,w)),device=device,dtype=torch.int32)
            torch.distributed.all_reduce(equal,op=torch.distributed.ReduceOp.MIN,group=ep.device_group)
            if not equal.item():raise RuntimeError('split64 real-weight parity failed')
            print('D8_SPLIT64_EXACT rank',ep.rank_in_group,flush=True)
        self.logged=True

