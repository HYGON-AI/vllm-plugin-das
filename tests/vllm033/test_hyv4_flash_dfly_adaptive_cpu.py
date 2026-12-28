"""Native Core feedback/admission checks; no HIP or model qualification."""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash.dfly_adaptive import requested
from hcu_vllm_das.models.hy_v4_flash.dfly_speculator import HYV4DFlySpeculator
from hcu_vllm_das.models.hy_v4_flash import swa
from hcu_vllm_das.models.hy_v4_flash.indexpool_cache import (
    IndexPoolBackend, IndexPoolTailBackend, IndexPoolMetadataBuilder)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.worker.gpu.attn_utils import (
    get_query_lens_mismatch_unsupported_backend,
    get_varlen_cudagraph_unsupported_backend)


def spec():
    return NS(method='dfly', enable_adaptive_verification=True, enforce_eager=False,
              num_speculative_tokens=5, parallel_drafting=False,
              rejection_sample_method='standard',
              target_model_config=NS(enforce_eager=False,
                  hf_text_config=NS(model_type='hy_v4_flash'),
                  multimodal_config=NS(language_model_only=True)))


def test_adaptive_requires_explicit_flash_graph_opt_in(monkeypatch):
    item = spec()
    monkeypatch.delenv('HCU_HY4_FLASH_EXPERIMENTAL_DFLY_AV', raising=False)
    with pytest.raises(ValueError, match='explicit opt-in'):
        requested(item)
    item.enable_adaptive_verification = False
    assert not requested(item)
    assert not requested(None)
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_DFLY_AV', '1')
    item.enable_adaptive_verification = True
    assert requested(item)
    for owner, name, value in ((item, 'enforce_eager', True),
            (item.target_model_config, 'enforce_eager', True),
            (item.target_model_config.hf_text_config, 'model_type', 'hy_v4'),
            (item.target_model_config.multimodal_config, 'language_model_only', False)):
        before = getattr(owner, name)
        setattr(owner, name, value)
        with pytest.raises(ValueError):
            requested(item)
        setattr(owner, name, before)


@pytest.mark.parametrize('builder_cls', [swa.FlashSparseMetadataBuilder,
                                       swa.FlashSWAMetadataBuilder])
@pytest.mark.parametrize('adaptive', [False, True])
def test_native_varlen_admission_and_nonuniform_decode_split(monkeypatch, builder_cls, adaptive):
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_DFLY_AV', '1')
    item = spec()
    item.enable_adaptive_verification = adaptive
    cfg = NS(speculative_config=item, use_v2_model_runner=True)

    def parent_init(self, *args):
        self.use_hisparse = False
        self.fp8_use_mixed_batch = False

    monkeypatch.setattr(swa.CompactPrefillMetadataBuilder, '__init__', parent_init)
    monkeypatch.setattr(swa, 'is_hcu_platform', lambda: False)
    builder = builder_cls(None, ['layer'], cfg, torch.device('cpu'))
    group = NS(layer_names=['layer'], kv_cache_spec=None, backend=swa.FlashSparseBackend,
               get_metadata_builder=lambda index: builder)
    unsupported = get_varlen_cudagraph_unsupported_backend([[group]], cfg, 6)
    assert (unsupported is None) == adaptive
    assert builder.require_uniform_decodes == (not adaptive)
    # Padding has zero queries. AV can redistribute the same host token total.
    for lengths in ([6, 6, 6, 0], [1, 6, 2, 0], [1, 1, 1, 0]):
        starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
        meta = NS(max_query_len=6, num_reqs=4, num_actual_tokens=int(starts[-1]),
                  query_start_loc_cpu=starts)
        result = split_decodes_and_prefills(meta, decode_threshold=6,
                                            require_uniform=builder.require_uniform_decodes)
        if adaptive or lengths[0] == lengths[1]:
            assert result == (4, 0, sum(lengths), 0)
        else:
            assert result[1] > 0
    # The opt-in must not mutate the inherited default for other builders.
    assert swa.CompactPrefillMetadataBuilder.require_uniform_decodes is True


def test_all_target_cache_groups_admit_device_varlen_without_changing_core(monkeypatch):
    import ast
    import hashlib
    import inspect
    from hcu_vllm_das.models.hy_v4_flash import indexpool_cache, hisparse_planner_compat
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

    digest = hashlib.sha256(ast.dump(ast.parse(inspect.getsource(indexpool_cache)),
                                    include_attributes=False).encode()).hexdigest()
    assert hisparse_planner_compat._ABI[indexpool_cache.__name__] == digest
    monkeypatch.setenv('HCU_HY4_FLASH_EXPERIMENTAL_DFLY_AV', '1')
    cfg = NS(speculative_config=spec(), use_v2_model_runner=True,
             parallel_config=NS(prefill_context_parallel_size=1,
                                decode_context_parallel_size=1),
             model_config=NS(max_model_len=262144))
    # Core remains unsupported on this fixture. Local cache backends must
    # declare their own device-only row planning instead of inheriting it.
    monkeypatch.setattr(DeepseekV32IndexerBackend,
                        'supports_device_cpu_query_lens_mismatch', classmethod(lambda cls: False))
    monkeypatch.setattr(swa.CompactPrefillMetadataBuilder, '__init__',
                        lambda self, *args: setattr(self, 'use_hisparse', False))
    monkeypatch.setattr(swa, 'is_hcu_platform', lambda: False)
    groups = []
    for index, backend in enumerate((swa.FlashSparseBackend, swa.FlashSWABackend,
                                    IndexPoolBackend, IndexPoolTailBackend)):
        builder = backend.get_builder_cls().__new__(backend.get_builder_cls())
        groups.append(NS(layer_names=[f'layer{index}'], backend=backend,
                         kv_cache_spec=None, get_metadata_builder=lambda i, b=builder: b))
    assert get_query_lens_mismatch_unsupported_backend([groups]) is None
    assert get_varlen_cudagraph_unsupported_backend([groups], cfg, 6) is None
    assert not DeepseekV32IndexerBackend.supports_device_cpu_query_lens_mismatch()
    assert IndexPoolBackend.get_builder_cls() is IndexPoolMetadataBuilder
    assert IndexPoolTailBackend.get_builder_cls() is IndexPoolMetadataBuilder


@pytest.mark.parametrize('step', [0, 2, 4])
def test_greedy_sampling_uses_native_predict_and_verification_feedback(step):
    draft = HYV4DFlySpeculator.__new__(HYV4DFlySpeculator)
    draft.enable_adaptive_verification = True
    draft.use_confidence_head = False
    draft.use_local_argmax_reduction = False
    draft.draft_logits = None
    draft.anchors = torch.tensor([17, 39, 100])
    draft.idx_mapping = torch.tensor([2, 0, -1])
    draft.temperature = torch.tensor([0.6, 0.0, 0.9])
    draft.seeds = torch.tensor([42, 17, 39])
    draft._step_cols = [torch.tensor(i, dtype=torch.int32) for i in range(5)]
    draft.draft_token_confidence_probs = torch.full((3, 5), -1.)
    logits = torch.tensor([[0., 3., 1., 2.], [4., 1., 0., 3.]])
    draft.model = NS(compute_logits=lambda hidden: hidden)
    seen = []

    def predict(actual, indices, column, out, temperature):
        assert torch.equal(actual, logits)
        assert indices.tolist() == [2, 0]
        assert int(column) == step and temperature is draft.temperature
        out[:actual.shape[0], column.long()] = actual.softmax(-1).amax(-1)
        seen.append('predict')

    def observe(indices, sampled, rejected):
        assert indices.tolist() == [2, 0]
        assert sampled.tolist() == [step + 1, 1]
        assert rejected.tolist() == [0, step]
        seen.append('observe')

    draft.acceptance_estimator = NS(predict=predict, step=observe)
    actual = draft._sample_step(step, logits)
    assert actual.tolist() == [1, 0]
    torch.testing.assert_close(draft.draft_token_confidence_probs[:2, step],
                               logits.softmax(-1).amax(-1))
    assert (draft.draft_token_confidence_probs[2] == -1).all()
    draft.observe_verification(draft.idx_mapping[:2], torch.tensor([step + 1, 1]),
                               torch.tensor([0, step]))
    assert seen == ['predict', 'observe']
