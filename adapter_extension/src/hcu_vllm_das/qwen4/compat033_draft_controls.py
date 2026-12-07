# SPDX-License-Identifier: Apache-2.0
"""Explicit idle-only draft vocabulary experiments with native graph recapture.

Controllers must check API request metrics and flush prefix cache before/after.
Native MTP weights, rejection sampling and target graphs are preserved.
"""
def configure_and_recapture(worker, limit):
    import os,time,torch
    import vllm
    from packaging.version import Version
    from vllm.config import set_current_vllm_config
    from vllm.config.compilation import CUDAGraphMode
    assert Version(vllm.__version__).release[:2] == (0,33)
    assert limit in (131072,196608)
    config=worker.vllm_config
    assert config.speculative_config.method == 'mtp' and config.num_speculative_tokens == 2
    assert config.scheduler_config.max_num_seqs == 1
    assert all(getattr(config.parallel_config,k)==1 for k in ('tensor_parallel_size','pipeline_parallel_size','data_parallel_size'))
    spec=worker.model_runner.speculator
    draft=worker.model_runner.get_draft_model();head=draft.lm_head
    assert type(head.quant_method).__name__ in ('DraftVocabLMHeadMethod','DraftVocabLinearLMHeadMethod')
    assert getattr(head,'_hcu_draft_bf16_refine_block',0)==0 and not getattr(head,'_hcu_draft_vocab_ranges',None)
    previous=head._hcu_draft_vocab_limit
    managers=[spec.prefill_cudagraph_manager,spec.decode_cudagraph_manager]
    snapshots=[]
    for manager in managers:
        assert manager.graphs and all(d.cg_mode==CUDAGraphMode.FULL for d in manager.graphs)
        snapshots.append((manager,dict(manager.graphs),manager._graphs_captured))
    torch.cuda.synchronize();start=time.monotonic()
    try:
        head._hcu_draft_vocab_limit=limit
        for manager,_,_ in snapshots:
            manager.graphs.clear();manager._graphs_captured=False
        with torch.inference_mode(),set_current_vllm_config(config):
            spec.capture()
        torch.cuda.synchronize()
        for manager,graphs,_ in snapshots:
            assert set(manager.graphs)==set(graphs) and manager._graphs_captured
        os.environ['HCU_QWEN4_DRAFT_VOCAB_LIMIT']=str(limit)
        return dict(previous_limit=previous,limit=limit,recaptured=True,seconds=time.monotonic()-start,graph_counts=[len(m.graphs) for m in managers],scope='Explicit native MTP graph recapture between benchmarks; discard prefix cache before/after. Target BF16 head/graphs and native verification unchanged.')
    except BaseException:
        head._hcu_draft_vocab_limit=previous
        for manager,graphs,flag in snapshots:
            manager.graphs=graphs;manager._graphs_captured=flag
        raise
