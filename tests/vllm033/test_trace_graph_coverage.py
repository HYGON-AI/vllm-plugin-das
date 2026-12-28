"""No-device tests of asynchronous host/device attribution in trace analysis."""
from pathlib import Path
import runpy


extract=runpy.run_path(str(Path(__file__).resolve().parents[2]/
    'experiments/hy4_four4/resume22/trace_graph_coverage.py'))['extract']


def events():
    return [
        dict(ph='X',cat='user_annotation',name='execute_context_1(8192)',ts=100,dur=50,args={'External id':7}),
        dict(ph='X',cat='cuda_runtime',name='hipGraphLaunch',ts=110,dur=1),
        dict(ph='X',cat='gpu_user_annotation',name='execute_context_1(8192)',ts=1000,dur=50,tid=101,args={'External id':7}),
        dict(ph='X',cat='kernel',name='paged_mqa_test',ts=1010,dur=10),
    ]


def test_early_host_launch_matches_the_host_step():
    row,=extract(events(),'fixture')
    assert row['host_graph_launches']==1
    assert row['annotated_global_tokens']==8192
    assert row['matching_gpu_annotation']
    assert row['mqa_kernel_calls']=={'paged_mqa_test':1}


def test_a_launch_during_the_gpu_span_but_outside_host_span_is_not_attributed():
    data=events();data[1]['ts']=1015
    row,=extract(data,'fixture')
    assert row['host_graph_launches']==0


def test_missing_gpu_annotation_does_not_erase_host_launch_evidence():
    row,=extract(events()[:2],'fixture')
    assert row['host_graph_launches']==1
    assert not row['matching_gpu_annotation']
    assert row['mqa_kernel_calls']=={}
