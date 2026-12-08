# SPDX-License-Identifier: Apache-2.0
"""Read-only actual loaded MTP head and shared-index compatibility evidence."""
def audit(worker):
    import torch
    target=worker.model_runner.get_model()
    target=target.get_language_model() if hasattr(target,'get_language_model') else target
    draft=worker.model_runner.get_draft_model()
    head=draft.lm_head
    ids=[0,1,65535,131071,131072,196607,248319]
    ix=torch.tensor(ids,dtype=torch.long,device=head.weight.device)
    bf=head.weight.index_select(0,ix).float().cpu()
    actual=head._hcu_head_int8_weight.index_select(1,ix).t().cpu()
    scale=head._hcu_head_int8_scale.index_select(0,ix).cpu()
    amax=bf.abs().amax(1,keepdim=True)
    # Scalar reciprocal multiplication may round differently from tl.div_rn.
    inv=torch.where(amax==0,0.,torch.div(torch.full_like(amax,127.),amax))
    expected=(bf*inv).round().clamp(-128,127).to(torch.int8)
    scale_expected=amax/127.
    head_quant_bitexact = bool(torch.equal(expected, actual))
    head_scale_bitexact = bool(torch.equal(scale_expected, scale))
    target_buffers={m.topk_indices_buffer.data_ptr() for m in target.modules() if hasattr(m,'topk_indices_buffer')}
    aliases=[]
    for name,m in draft.named_modules():
        if hasattr(m,'topk_indices_buffer'):
            aliases.append(dict(name=name,shared_with_target=m.topk_indices_buffer.data_ptr() in target_buffers))
    spec=worker.model_runner.speculator
    groups=[]
    for group_list in spec.attn_groups:
        for group in group_list:
            builder=group.get_metadata_builder()
            groups.append(dict(backend=group.backend.get_name(),builder=type(builder).__module__+'.'+type(builder).__name__,supports_update=bool(builder.supports_draft_decode_metadata_update)))
    # Sample actual loaded gate/up/down weights and their scales against the
    # checkpoint. This checks target + MTP, projection halves and expert IDs.
    import json,re
    from pathlib import Path
    from safetensors import safe_open
    checkpoint=Path(worker.vllm_config.model_config.model)
    index=json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map']
    weight_checks=[]
    for scope,model in [('target',target),('draft',draft)]:
        for name,m in model.named_modules():
            if not hasattr(m,'w13_weight_scale') or not hasattr(m,'w13_weight'):
                continue
            match=re.search(r'model.layers.(\d+).mlp.experts',name)
            if match is None:
                continue
            layer=int(match.group(1))
            prefix=('model.language_model.layers.' if scope=='target' else 'mtp.layers.')+str(layer)+'.mlp.experts.'
            for attr,key in [('w13_weight','gate_up_proj'),('w2_weight','down_proj'),('w13_weight_scale','gate_up_proj.weight_scale'),('w2_weight_scale','down_proj.weight_scale')]:
                t=getattr(m,attr);shape=list(t.shape)
                experts=[0,127,255]
                rows=sorted(set([0,shape[1]//2-1,shape[1]//2,shape[1]-1]))
                cols=sorted(set([0,shape[2]//2,shape[2]-1]))
                samples=[(e,r,c) for e in experts for r in rows for c in cols]
                ix=torch.tensor(samples,dtype=torch.long,device=t.device)
                actual=t[ix[:,0],ix[:,1],ix[:,2]].cpu()
                key=prefix+key
                with safe_open(str(checkpoint/index[key]),framework='pt',device='cpu') as f:
                    src=f.get_slice(key)
                    expected=torch.stack([src[e:e+1,r:r+1,c:c+1].reshape(()) for e,r,c in samples])
                weight_checks.append(dict(scope=scope,layer=layer,parameter=attr,checkpoint_key=key,samples=len(samples),bitexact=bool(torch.equal(actual,expected))))
    assert len(weight_checks)==164 and all(r['bitexact'] for r in weight_checks),weight_checks
    from .compat033_mtp_padding import audit as padding_audit
    return dict(prefill_padding=padding_audit(),target_and_draft_bf16_weight_same_object=head.weight is target.lm_head.weight,
        target_method=type(target.lm_head.quant_method).__name__,draft_method=type(head.quant_method).__name__,
        head_sample_token_ids=ids,head_int8_matches_cpu_round_to_even=head_quant_bitexact,
        head_scale_matches_cpu=head_scale_bitexact,head_scale_max_abs=float((scale_expected-scale).abs().max()),
        draft_vocab_limit=getattr(head,'_hcu_draft_vocab_limit',None),index_buffer_aliases=aliases,
        checkpoint_parameter_sample_checks=weight_checks,all_checkpoint_samples_bitexact=all(r['bitexact'] for r in weight_checks),
        draft_metadata_groups=groups,supports_decode_metadata_update=spec.supports_decode_metadata_update,
        scope='Actual loaded sampled head rows, CPU independent requantization; metadata supports flag and shared index aliases. Does not establish whole model equivalence across versions.')
