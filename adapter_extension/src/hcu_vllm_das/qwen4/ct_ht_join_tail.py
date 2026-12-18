"""Isolated TP1/DP2-HT shared epilogue probe, disabled until explicitly armed.
Only the shared-expert pointwise scale is delayed. Leave the native modular
entry, HT event wait, final copy, quantizers and projections in place.
"""
import torch
from .ct_ht_shared_epilogue_fast import merge


class GuardedTail:
    def __init__(self,runner,group):
        assert group.world_size==1 and type(runner).__name__=='MoERunner'
        assert runner.routed_scaling_factor==1.0 and runner.routed_input_transform is None
        assert runner.routed_output_transform is None and not runner.enable_dbo
        assert not runner.moe_config.is_sequence_parallel and not runner._fse_fuse_gate
        assert runner.moe_config.hidden_dim==runner.moe_config.hidden_dim_unpadded==2048
        assert not runner._quant_method.has_unpadded_output
        self.runner=runner;self.shared=runner._shared_experts._layer
        assert type(self.shared).__name__=='Qwen2MoeMLP' and self.shared.expert_gate is not None
        self.r0=runner.forward;self.s0=self.shared.forward
        self.live=False;self.armed=False;self.scale=None;self.good=0;self.bad=0;self.used=0
        self.sizes=set();self.entered=False

    def shared_step(self,x):
        if not self.entered:return self.s0(x)
        if self.scale is not None:raise RuntimeError('several shared expert outputs')
        z=self.shared;up,_=z.gate_up_proj(x);act=z.act_fn(up);value,_=z.down_proj(act)
        self.scale=torch.sigmoid(z.expert_gate(x)[0])
        return value

    def forward(self,hidden_states,router_logits,input_ids=None,shared_experts_input=None):
        h=hidden_states;runner=self.runner
        if (not self.armed or self.bad or input_ids is not None or shared_experts_input is not None
            or h.ndim!=2 or h.shape[1]!=2048 or not 1408<=h.shape[0]<=8192
            or h.dtype!=torch.bfloat16 or not h.is_cuda or not h.is_contiguous()
            # The serial route check runs first. It cannot fill the last four
            # qualification slots: reserve them for real full-budget steps.
            or (not self.live and (self.good>=12 or (self.good>=8 and h.shape[0]!=8192)))):
            return self.r0(h,router_logits,input_ids,shared_experts_input)
        if self.entered or self.scale is not None:raise RuntimeError('non-reentrant HT only')
        self.entered=True
        try:
            x,y=runner.apply_routed_input_transform(h)
            x,pre,post=runner._maybe_pad_hidden_states(y,x)
            assert pre is None and post is None
            shared,routed=runner._forward_entry(x,router_logits,y,None,runner._encode_layer_name(),0)
            assert self.scale is not None and shared.shape==routed.shape==h.shape
            reduced=runner._fused_output_is_reduced
            routed,reduced=runner._maybe_reduce_routed_output_before_transform(routed,reduced)
            shared=runner._maybe_reduce_shared_expert_output(shared,reduced)
            shared,routed=runner._maybe_apply_routed_scale_to_output(shared,routed)
            routed=runner.apply_routed_output_transform(routed)
            assert self.scale.shape==(len(h),1) and shared.dtype==routed.dtype==self.scale.dtype==h.dtype
            z=merge(shared,self.scale,routed,1024,4)
            if self.live:self.used+=1
            else:
                ref=(self.scale*shared)+routed
                if torch.equal(z.view(torch.int16),ref.view(torch.int16)):
                    self.good+=1;self.sizes.add(len(h))
                else:self.bad+=1
                z=ref
            return runner._maybe_add_zero_expert_output(runner._maybe_reduce_final_output(z,post,reduced))
        finally:
            self.entered=False;self.scale=None

    def arm(self):
        assert not self.armed and not self.entered and not self.live
        assert 'forward' not in vars(self.runner) and 'forward' not in vars(self.shared)
        self.runner.forward=self.forward;self.shared.forward=self.shared_step;self.armed=True

    def freeze(self):
        assert self.armed and self.good>=8 and 8192 in self.sizes and not self.bad
        self.live=True

    def close(self):
        assert self.armed and not self.entered and self.scale is None
        assert self.runner.forward==self.forward and self.shared.forward==self.shared_step
        del self.runner.forward;del self.shared.forward
        self.armed=self.live=False
