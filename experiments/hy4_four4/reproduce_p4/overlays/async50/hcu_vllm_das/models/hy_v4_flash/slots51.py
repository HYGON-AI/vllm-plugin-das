"""Diagnostic only. Never record prompt contents, request IDs or output values."""
import json
import os
import time

def before(engine, root):
    if not root or not os.path.isfile(os.path.join(root,'trace_slots.enabled')):
        return None
    pending = sum(1 for r in engine.running
                  if r.num_output_placeholders > 0 and
                  r.num_computed_tokens + 2 - r.num_output_placeholders >= r.num_prompt_tokens + r.max_tokens)
    return dict(ts_ns=time.time_ns(), running_before=len(engine.running), pending=pending,
                queued_before=len(engine.waiting), capacity=engine.max_num_active_reqs,
                slots=engine.max_num_running_reqs, budget=engine.max_num_scheduled_tokens,
                streaming=engine.num_waiting_for_streaming_input)

def after(engine, snap, result, root):
    if snap is None:
        return
    snap.update(running_after=len(engine.running), queued_after=len(engine.waiting),
                tokens=sum(result.num_scheduled_tokens.values()),
                chunks=sorted(result.num_scheduled_tokens.values()), new=len(result.scheduled_new_reqs),
                preempted=len(result.preempted_req_ids or ()))
    with open(os.path.join(root, 'trace_slots.%d.jsonl'%os.getpid()),'a') as f:
        f.write(json.dumps(snap)+'\n')
