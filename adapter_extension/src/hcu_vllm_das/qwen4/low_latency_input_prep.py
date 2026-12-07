# SPDX-License-Identifier: Apache-2.0
"""Default-off Qwen4 BS1/MTP2 input preparation, preserving native fallback."""
import ast
import functools
import hashlib
import inspect
import os
import textwrap
import numpy as np
import torch

SOURCE_SHA='c2d1f6d30cfd76b11cb89806953dd94601c1359cc215b5ef007d143473fcd1fa'
_audit=dict(enabled=False,selected_calls=0,fallback_calls=0,source_sha256=None)


def admitted(owner,scheduler,batch,desc):
    try:
        if (owner.num_speculative_steps!=2 or owner.model_state.num_new_sampled_tokens_per_step!=1
                or owner.adaptive_verification is not None or owner.pcp_manager is not None
                or owner.batch_sharder is not None or owner.fast_prefill is not None
                or owner.model_config.rswa_window is not None):return False
        if (batch.has_prefill or not batch.decode_graph_eligible or batch.num_tokens!=3
                or len(batch.req_ids)!=1 or desc.num_reqs not in (None,1)
                or desc.num_tokens not in (3,4)):return False
        scheduled=batch.num_scheduled_tokens;drafted=batch.num_draft_tokens_np;mapping=batch.idx_mapping_np
        if any(not isinstance(x,np.ndarray) or x.shape!=(1,) or not np.issubdtype(x.dtype,np.integer)
               for x in (scheduled,drafted,mapping)):return False
        if int(scheduled[0])!=3 or int(drafted[0])!=2:return False
        slot=int(mapping[0]);state=owner.req_states
        if (slot<0 or slot>=state.draft_tokens.shape[0] or state.draft_tokens.shape[1]!=2
                or state.draft_tokens.dtype!=torch.int64):return False
        spec=scheduler.scheduled_spec_decode_tokens
        if set(spec)!={batch.req_ids[0]} or len(spec[batch.req_ids[0]])!=2:return False
        # Native CPU request-state invariant: decode has finished its prompt.
        if (batch.is_prefilling_np.shape!=(1,) or bool(batch.is_prefilling_np[0])
                or int(batch.num_computed_prefill_tokens_np[0])<int(batch.prefill_len_np[0])):return False
        return True
    except (AttributeError,IndexError,KeyError,TypeError,ValueError):return False


def select(owner,scheduler,batch,desc):
    chosen=admitted(owner,scheduler,batch,desc)
    _audit['selected_calls' if chosen else 'fallback_calls']+=1
    return chosen


def fused(owner,idx,qsl,cu,total):
    from .low_latency_input_prep_candidate import prepare
    return prepare(idx,qsl,owner.req_states.num_computed_tokens.gpu,
                   owner.input_buffers.positions,owner.input_buffers.seq_lens,
                   owner.input_buffers.input_ids,owner.req_states.last_sampled_tokens,
                   owner.req_states.prefill_len.gpu,owner.req_states.draft_tokens,cu,total,
                   max_expand=3,new=1)


def rewrite(original):
    source=textwrap.dedent(inspect.getsource(original))
    sha=hashlib.sha256(source.encode()).hexdigest()
    if sha!=SOURCE_SHA:raise RuntimeError('Native input-preparer source contract changed')
    tree=ast.parse(source);fn=tree.body[0];assert isinstance(fn,ast.FunctionDef)
    counts=dict(expand=0,positions=0,combine=0)
    class Patch(ast.NodeTransformer):
        def visit_If(self,node):
            if (len(node.body)==1 and isinstance(node.body[0],ast.Assign)
                    and isinstance(node.body[0].value,ast.Call)
                    and isinstance(node.body[0].value.func,ast.Name)
                    and node.body[0].value.func.id=='expand_idx_mapping'):
                counts['expand']+=1
                node.test=ast.BoolOp(op=ast.And(),values=[node.test,ast.UnaryOp(op=ast.Not(),operand=ast.Name(id='_hcu_prep_selected',ctx=ast.Load()))])
            return self.generic_visit(node)
        def visit_Expr(self,node):
            if (isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name)
                    and node.value.func.id=='prepare_pos_seq_lens'):
                counts['positions']+=1
                return ast.If(test=ast.UnaryOp(op=ast.Not(),operand=ast.Name(id='_hcu_prep_selected',ctx=ast.Load())),body=[node],orelse=[])
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if (isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name)
                    and node.value.func.id=='combine_sampled_and_draft_tokens'):
                counts['combine']+=1
                replacement=ast.parse('expanded_idx_mapping, expanded_local_pos, logits_indices = _hcu_fused_input_prep(self, idx_mapping, query_start_loc, cu_num_logits, total_num_logits)').body[0]
                return ast.If(test=ast.Name(id='_hcu_prep_selected',ctx=ast.Load()),body=[replacement],orelse=[node])
            return self.generic_visit(node)
    tree=Patch().visit(tree);assert counts==dict(expand=1,positions=1,combine=1),counts
    fn.body.insert(0,ast.parse('_hcu_prep_selected = _hcu_select_input_prep(self, scheduler_output, batch_req_state, batch_desc)').body[0])
    ast.fix_missing_locations(tree);namespace=dict(original.__globals__)
    namespace.update(_hcu_select_input_prep=select,_hcu_fused_input_prep=fused)
    exec(compile(tree,'<hcu-qwen4-native-input-prep>','exec'),namespace)
    return functools.update_wrapper(namespace[original.__name__],original),sha


def enable():
    if os.getenv('HCU_QWEN4_INPUT_PREP_FUSION','0')!='1' or _audit['enabled']:return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    replacement,sha=rewrite(GPUModelRunner.prepare_inputs)
    GPUModelRunner.prepare_inputs=replacement
    _audit.update(enabled=True,source_sha256=sha)


def audit():return dict(_audit)
