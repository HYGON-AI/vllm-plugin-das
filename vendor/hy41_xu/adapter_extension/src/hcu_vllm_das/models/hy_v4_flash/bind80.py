"""Only qualified small GEMMs, per-instance, keep the original linear and parameter/bias ownership."""
import os,copy,torch
from .roc80 import call
from .plan80 import RULES as BASE80
RULES=dict(BASE80)
RULES.update({('dense122_gateup',12):(27648,3072,'NN',3856),
              ('dense122_gate',12):(8192,3072,'TN',24316),
              ('dense122_out',12):(3072,8192,'TN',24316),
              ('dense122_qb',12):(8192,1024,'NN',3962)})
RULES.update({('dense122_gateup', 48): (27648, 3072, 'NN', 3485), ('dense129_down', 48): (3072, 13824, 'TN', 24282), ('dense122_gate', 48): (8192, 3072, 'NN', 3959), ('dense122_out', 48): (3072, 8192, 'TN', 24282), ('dense122_qb', 48): (8192, 1024, 'NN', 3959)})
from torch.nn import functional as F
_PACK={}
_SEEN=set()
def _pack(w,role):
    # Retain the original weight too. Avoid pointer reuse and keep the transposed
    # bank valid across all graph replays of this private inference-only service.
    key=(role,w.device,w.data_ptr(),tuple(w.shape),tuple(w.stride()))
    if key not in _PACK:
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('D80 NN packing missed warmup')
        _PACK[key]=(w,w.T.contiguous())
    return _PACK[key][1]
def _do(x,w,role):
    m,k=x.shape
    rule=RULES.get((role,m))
    if (rule is None or w.shape!=(rule[0],rule[1]) or k!=rule[1] or not x.is_contiguous()
         or x.dtype!=w.dtype or x.dtype!=(torch.float32 if role=='router' else torch.bfloat16)
         or not x.is_cuda or x.device!=w.device or not w.is_contiguous()
         or torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0]!='gfx938'):
        return None
    n,k,layout,idx=rule
    weight=_pack(w,role) if layout=='NN' else w
    result=call(x,weight,n,k,layout,idx)
    if torch.cuda.is_current_stream_capturing() and (role,m) not in _SEEN:
        _SEEN.add((role,m))
        print('DG80_CAPTURE',role,m,layout,idx,flush=True)
    return result

@torch.library.custom_op('hy41_d80::linear',mutates_args=(),device_types='cuda')
def linear(x:torch.Tensor,w:torch.Tensor,role:str)->torch.Tensor:
    out=_do(x,w,role)
    return F.linear(x,w) if out is None else out
@linear.register_fake
def _(x,w,role):return x.new_empty((x.shape[0],w.shape[0]))

def _dispatch(layer,x,w,bias):
    if (bias is None and x.is_cuda and x.ndim==2 and w.ndim==2 and x.is_contiguous()
            and w.is_contiguous() and not torch.is_grad_enabled()):
        return linear(x,w,layer._d80_role)
    return layer._d80_base(layer,x,w,bias)

def bind(layers):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    _PACK.clear()
    count={}
    for layer in layers:
        if layer.layer_idx==0:
            att=layer.self_attn
            for role,module in [('dense122_gateup',layer.mlp.gate_up_proj),('dense129_down',layer.mlp.down_proj),('dense122_gate',att.linear_gate),
                                ('dense122_qb',att.q_b_proj),('dense122_out',att.o_proj)]:
                method=module.quant_method
                n,k,layout,idx=RULES[role,48]
                assert (isinstance(method,UnquantizedLinearMethod) and module.bias is None
                        and getattr(module,'tp_size',1)==1 and hasattr(method,'_gemm_impl')
                        and module.weight.shape==(n,k) and module.weight.is_contiguous()
                        and module.weight.dtype==torch.bfloat16 and module.weight.is_cuda), (role,type(method),module.weight.shape)
                if layout=='NN' or RULES.get((role,12),(0,0,'TN'))[2]=='NN':_pack(module.weight,role)
                if not hasattr(module,'_d80_role'):
                    module._d80_role=role
                    module._d80_base=method._gemm_impl
                    module.quant_method=copy.copy(method)
                    module.quant_method._gemm_impl=_dispatch
            print('D122_BOUND',flush=True)
            continue
        if not 1<=layer.layer_idx<=41:continue
        layer.self_attn._use_d80=True
        m=layer.mlp
        for role,module in [('router',m.gate),('latent_down',m.routed_expert_down_proj),
                            ('latent_up',m.routed_expert_up_proj),('shared_gate_up',m.shared_experts.gate_up_proj),
                            ('shared_down',m.shared_experts.down_proj)]:
            if not any(k[0]==role for k in RULES):continue
            method=module.quant_method
            assert (isinstance(method,UnquantizedLinearMethod) and module.bias is None
                    and hasattr(method,'_gemm_impl') and getattr(module,'tp_size',1)==1), (role,type(method))
            if not hasattr(module,'_d80_role'):
                module._d80_role=role
                module._d80_base=method._gemm_impl
                module.quant_method=copy.copy(method)
                module.quant_method._gemm_impl=_dispatch
            count[role]=count.get(role,0)+1
    assert count and all(n==41 for n in count.values()),count
    print('DG80_BOUND',count,flush=True)

@torch.library.custom_op('hy41_d80::qkv',mutates_args=(),device_types='cuda')
def qkv80(x:torch.Tensor,w:torch.Tensor)->torch.Tensor:
    from .correction import QKV
    choice=_do(x,w,'qkv')
    if choice is not None:return choice
    if x.shape[0] in QKV and x.is_contiguous():return F.linear(x,w)
    a=_do(x,w[:1024],'qa');b=_do(x,w[1024:],'kv')
    if a is None:a=F.linear(x,w[:1024])
    if b is None:b=F.linear(x,w[1024:])
    return torch.cat((a,b),1)
@qkv80.register_fake
def _(x,w):return x.new_empty((x.shape[0],1600))

