# SPDX-License-Identifier: Apache-2.0
"""Long-lived KDA state and repeated metadata equivalence gates."""
from dataclasses import fields
import importlib
import json
import os
from pathlib import Path

import pytest
import torch

from tests.kernels.test_kimi_k31_recurrent_candidate import make_case
from tests.kernels.test_kimi_k31_decode_metadata import cpu_inputs, gpu_builder, _BUFFERS


def _save(name, data, tmp_path):
    directory = Path(os.environ.get('VLLM_HCU_PRECISION_REPORT_DIR', str(tmp_path)))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f'{name}.json').write_text(json.dumps(data, indent=2) + '\n')


def _errors(actual, expected):
    diff = actual.float() - expected.float()
    return {'max_abs': diff.abs().max().item(),
            'normalized_rmse': (diff.norm() / expected.float().norm().clamp_min(1e-30)).item()}


@pytest.mark.hcu
@pytest.mark.parametrize('lengths,padded,persistent,graph_mode', [
    ((8,) * 16, False, True, True),
    ((8, 3, 1, 0), False, False, True),
    ((8, 8, 1), True, True, True),
    ((1,) * 16, False, True, False),
])
def test_kda_256_steps_preserve_outputs_states_and_untouched_slots(
        lengths, padded, persistent, graph_mode, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip('requires one free HCU')
    native = importlib.import_module(
        'vllm.models.kimi_k3.amd.ops.third_party.kda.fused_recurrent').fused_recurrent_kda
    tuned = importlib.import_module('boltops.fla.kda').fused_recurrent_kda
    kw, initial = make_case(lengths, padded=padded)
    if persistent:
        kw['dt_bias'].fill_(-10.)  # weak forgetting exercises accumulation
        kw['A_log'].zero_()
    states = [initial.clone(), initial.clone()]
    outputs = [torch.full_like(kw['v'], 73.), torch.full_like(kw['v'], 73.)]
    untouched = torch.ones(initial.shape[0], device='cuda', dtype=torch.bool)
    for row, length in enumerate(lengths):
        untouched[kw['ssm_state_indices'][row, :length].long()] = False
    untouched[0] = True  # NULL_BLOCK_ID must never be written
    functions = [native, tuned]
    def invoke(index):
        extra = {'null_state_index': 0} if index else {}
        return functions[index](**kw, initial_state=states[index],
                                out=outputs[index], fuse_gate=True, **extra)
    for index in range(2):
        invoke(index)
    graphs = []
    if graph_mode:
        for index in range(2):
            with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
                invoke(index)
            graphs.append(graph)
    for state, output in zip(states, outputs):
        state.copy_(initial); output.fill_(73.)
    report = {'lengths': lengths, 'null_padding': padded, 'weak_forgetting': persistent,
              'graph': graph_mode, 'steps': 256, 'checkpoints': []}
    for step in range(1, 257):
        for name in ['q', 'k', 'v']:
            kw[name].normal_(0., .1)
        kw['raw_g'].normal_(0., .2)
        kw['raw_beta'].normal_(0., .3)
        kw['num_accepted_tokens'].copy_(
            (torch.arange(len(lengths), device='cuda', dtype=torch.int32) + step)
            % kw['ssm_state_indices'].shape[1] + 1)
        if padded:
            kw['num_accepted_tokens'][-1] = 1
        for index in range(2):
            graphs[index].replay() if graph_mode else invoke(index)
        torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-2, atol=2e-4)
        if step in (1, 8, 32, 128, 256):
            torch.testing.assert_close(states[1], states[0], rtol=2e-4, atol=2e-6)
            for state in states:
                assert torch.equal(state[untouched], initial[untouched])
                assert torch.isfinite(state).all()
            report['checkpoints'].append({'step': step,
                'output': _errors(outputs[1], outputs[0]),
                'state': _errors(states[1][~untouched], states[0][~untouched]),
                'untouched_exact': True})
    _save('kda_' + str(len(lengths)) + '_' + str(sum(lengths)) + '_' + str(padded),
          report, tmp_path)


@pytest.mark.hcu
def test_metadata_128_changing_batches_preserve_all_fields_and_scratch(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip('requires one free HCU')
    from vllm_hcu.patch.worker.op_opt._kimi_k3_decode_metadata import try_build
    native, fused = gpu_builder(7), gpu_builder(7)
    patterns = [(8,) * 16, (8, 3, 1, 0), (8, 0, 0), (8,) * 3, (8,) * 15]
    addresses = {name: getattr(fused, name).data_ptr() for name in _BUFFERS}
    for step in range(128):
        lengths = patterns[step % len(patterns)]
        _, common, drafts = cpu_inputs(lengths, num_spec=7)
        rows = common.num_reqs
        common.query_start_loc = common.query_start_loc_cpu.to('cuda')
        common.seq_lens = torch.arange(rows, device='cuda', dtype=torch.int32) * 17 + 1 + step * 17
        common.block_table_tensor = torch.arange(rows * 512, device='cuda', dtype=torch.int32).reshape(rows, 512)
        accepted = (torch.arange(rows, device='cuda', dtype=torch.int32) + step) % 8 + 1
        expected = native.build(0, common, accepted, drafts)
        actual = try_build(fused, common, accepted, drafts)
        assert actual is not None
        for field in fields(expected):
            lhs, rhs = getattr(actual, field.name), getattr(expected, field.name)
            if torch.is_tensor(rhs):
                assert lhs.dtype == rhs.dtype and torch.equal(lhs, rhs), field.name
            else:
                assert lhs == rhs, field.name
        for name in _BUFFERS:
            assert getattr(fused, name).data_ptr() == addresses[name]
            assert torch.equal(getattr(fused, name), getattr(native, name)), name
    _save('metadata_repeated', {'refreshes': 128, 'patterns': patterns,
                              'all_fields_and_scratch_exact': True,
                              'addresses_stable': True}, tmp_path)
