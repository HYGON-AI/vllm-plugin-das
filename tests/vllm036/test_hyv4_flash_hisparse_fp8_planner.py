# SPDX-License-Identifier: Apache-2.0
"""CPU-only geometry of the 64K HY4 Flash FP8-DS HiSparse plan.

Run directly with Python in a Core036/Plugin environment. Set
HYV4_HISPARSE_MODEL_CONFIG to also read the checkpoint's config.json. The
fallback fixture captures the same cache geometry, with no weights required.
"""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def model_geometry():
    config_path = os.environ.get("HYV4_HISPARSE_MODEL_CONFIG")
    if config_path:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return SimpleNamespace(**raw["text_config"])
    sparse_layers = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
    return SimpleNamespace(
        layer_types=["deepseek_sparse_attention" if i in sparse_layers else
                     "sliding_attention" for i in range(42)],
        kv_lora_rank=512, qk_rope_head_dim=64, swa_qk_rope_head_dim=64,
        sliding_window=512, index_topk=2048, compressed_indexer_compress_ratio=4,
    )


@unittest.skipUnless(find_spec("vllm") and find_spec("hcu_vllm_das"),
                     "requires installed Core036 and Plugin")
class TestHYV4FlashHiSparseFP8Planner(unittest.TestCase):
    def test_64k_dfly_fp8_plan_preserves_cache_geometry(self):
        import torch
        from vllm.config import AttentionConfig, CacheConfig, KVTransferConfig, VllmConfig
        from vllm.config import set_current_vllm_config
        from vllm.config.attention import HiSparseConfig
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import connector
        from vllm.model_executor.layers.attention import MLAAttention
        from vllm.v1.core import kv_cache_planning
        from vllm.v1.hisparse import binding, layout
        from vllm.v1.worker.utils import customize_layer_config
        from vllm.v1.attention.backend import MLAAttentionImpl
        from vllm.v1.core.single_type_kv_cache_manager import (
            CircularBufferManager, FullAttentionManager, SlidingWindowManager,
        )
        from vllm.v1.kv_cache_interface import (
            AttentionSpec, HiSparsePageSpec, HiSparseHotPageSpec,
            KVCacheGroupRole, MLAAttentionSpec, SparseCacheRole,
        )
        from vllm.platforms import current_platform
        from hcu_vllm_das.models.hy_v4_flash.indexpool_cache import IndexPoolCache
        from hcu_vllm_das.models.hy_v4_flash.swa import FlashSparseBackend, FlashSWABackend

        hf_config = model_geometry()
        class PlannerConfig(SimpleNamespace):
            max_concurrent_batches = VllmConfig.max_concurrent_batches
            max_in_flight_tokens = VllmConfig.max_in_flight_tokens

        config = PlannerConfig(
            attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
            cache_config=CacheConfig(block_size=256, cache_dtype="fp8_ds_mla",
                                     enable_prefix_caching=False),
            compilation_config=SimpleNamespace(static_forward_context={}),
            model_config=SimpleNamespace(
                hf_text_config=hf_config, dtype=torch.bfloat16, max_model_len=65792,
                original_max_model_len=65792, supports_kv_cache_grouping=False, use_mla=True,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=4, pipeline_parallel_size=1,
                prefill_context_parallel_size=1, decode_context_parallel_size=1,
                world_size=4, distributed_executor_backend="mp", nnodes_within_dp=1,
            ),
            scheduler_config=SimpleNamespace(
                disable_hybrid_kv_cache_manager=False, async_scheduling=True, async_scheduling_depth=2,
                max_num_batched_tokens=8256, max_num_seqs=4,
            ),
            speculative_config=SimpleNamespace(
                method="dfly", num_speculative_tokens=5, max_num_new_slots_for_drafting=0, parallel_drafting=False,
                use_eagle_block_drop=lambda: False,
            ),
            num_speculative_tokens=5, num_prefill_lookahead_tokens=0,
            num_reprefillable_tokens=0,
            use_v2_model_runner=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_buffer_device="cuda", kv_connector_extra_config={"host_pool_gib": 2},
            ),
        )
        connector_cls = connector.HiSparseConnector
        config.cache_config.kv_cache_layout = connector_cls.get_required_kvcache_layout(config)
        self.assertEqual(config.cache_config.kv_cache_layout, "BLHNC")

        layers = {}
        source_names, window_names = set(), set()
        with set_current_vllm_config(config):
            for layer_id, layer_type in enumerate(hf_config.layer_types):
                prefix = f"model.layers.{layer_id}.self_attn"
                name = f"{prefix}.attn"
                sliding = layer_type == "sliding_attention"
                # Real cache-spec producer with just its constructor's geometry fields.
                attn = MLAAttention.__new__(MLAAttention)
                torch.nn.Module.__init__(attn)
                attn.impl = SimpleNamespace(get_fp8_ds_mla_row_bytes=MLAAttentionImpl.get_fp8_ds_mla_row_bytes.__get__(attn))
                attn.kv_cache_dtype = config.cache_config.cache_dtype
                attn.head_size = hf_config.kv_lora_rank + (hf_config.swa_qk_rope_head_dim
                    if sliding else hf_config.qk_rope_head_dim)
                attn.attn_backend = FlashSWABackend if sliding else FlashSparseBackend
                attn.sliding_window = hf_config.sliding_window if sliding else None
                attn.topk_buffer_width = hf_config.index_topk
                attn.indexer = None if sliding else object()
                attn.non_causal_multi_token_decode = False
                layers[name] = attn
                if sliding:
                    window_names.add(name)
                else:
                    source_names.add(name)
                    for cache_name, tail in (("k_cache", False), ("tail_cache", True)):
                        index_name = f"{prefix}.indexer.{cache_name}"
                        layers[index_name] = IndexPoolCache(
                            index_name, config.cache_config,
                            hf_config.compressed_indexer_compress_ratio, tail=tail,
                        )

        self.assertEqual((len(source_names), len(window_names)), (12, 30))
        # The scheduler block is the least common multiple of 64-token
        # attention pages, 4:1 compressed 64-row index pages and the DFly ring.
        specs = {
            name: customize_layer_config(
                layer.get_attn_backend(), layer.get_kv_cache_config(config), name
            )
            for name, layer in layers.items()
        }
        self.assertEqual(config.cache_config.block_size, 256)
        with patch.object(current_platform, "get_hisparse_backend_cls",
                          return_value="vllm.v1.hisparse.backend.CUDAHiSparseBackend"):
            resolved = binding.resolve_hisparse_specs(config, specs, layers)
            self.assertEqual(len(resolved), len(layers) + 2 * len(source_names))
            for tp in (1, 2, 4, 8):
                config.parallel_config.tensor_parallel_size = tp
                config.parallel_config.world_size = tp
                workers = [dict(resolved) for _ in range(tp)]
                groups = kv_cache_planning.get_global_kv_cache_groups(config, workers)
                for depth, sequences in ((2, 4), (2, 8), (2, 16), (2, 32), (1, 4)):
                    config.scheduler_config.async_scheduling_depth = depth
                    config.scheduler_config.async_scheduling = depth > 1
                    config.scheduler_config.max_num_seqs = sequences
                    with self.subTest(tp=tp, depth=depth, sequences=sequences):
                        scheduler, plans = kv_cache_planning.plan_kv_cache(
                            config, workers, [12 << 30] * tp, groups
                        )
                        self.assertEqual(len(plans), tp)
                        self.assertGreater(scheduler.num_blocks, 0)
                        for plan in plans:
                            self.assertEqual(scheduler.num_blocks, plan.num_blocks)
                            self.assertLessEqual(max(t.size for t in plan.kv_cache_tensors
                                                     if not t.host_resident), 12 << 30)
                with self.assertRaises(ValueError):
                    kv_cache_planning.plan_kv_cache(config, workers, [1] * tp, groups)

        plan = plans[0]
        (host,) = [g for g in plan.kv_cache_groups if g.host_resident]
        self.assertTrue(host.enable_kv_transfer)
        self.assertEqual(set(host.kv_cache_specs), source_names)
        self.assertEqual(host.block_size, 256)
        self.assertEqual(plan.hisparse_host_block_stride, 12 * 256 * 656)
        self.assertEqual(plan.hisparse_host_num_blocks,
                         (2 << 30) // plan.hisparse_host_block_stride)
        self.assertGreaterEqual(plan.hisparse_host_num_blocks * host.block_size,
                                4 * config.model_config.max_model_len)
        placed = {
            name: (g, spec)
            for g in plan.kv_cache_groups
            for name, spec in g.kv_cache_specs.items()
        }
        self.assertEqual(set(placed), set(resolved))
        for name in source_names:
            source = host.kv_cache_specs[name]
            self.assertIsInstance(source, MLAAttentionSpec)
            self.assertEqual(source.page_size_bytes, 256 * 656)
            self.assertIs(source.cache_role, SparseCacheRole.SPARSE)
            for suffix, expected in (
                (layout.HISPARSE_DEVICE_SUFFIX, HiSparsePageSpec),
                (layout.HISPARSE_HOT_SUFFIX, HiSparseHotPageSpec),
            ):
                group, spec = placed[name + suffix]
                self.assertFalse(group.host_resident)
                self.assertFalse(group.enable_kv_transfer)
                self.assertIs(type(spec), expected)
                self.assertEqual((spec.block_size, spec.page_size_bytes), (256, 256 * 656))
        for name in window_names:
            group, spec = placed[name]
            self.assertIs(group.manager_cls, SlidingWindowManager)
            self.assertEqual(group.manager_config.params.sliding_window, 512)
            self.assertIsInstance(spec, MLAAttentionSpec)
            self.assertEqual(spec.page_size_bytes, 256 * 656)
            self.assertIs(layers[name].get_attn_backend(), FlashSWABackend)
        indexers = tails = 0
        for name, (group, spec) in placed.items():
            if name.endswith(".k_cache"):
                indexers += 1
                self.assertIs(group.role, KVCacheGroupRole.HISPARSE_INDEXER)
                self.assertIs(group.manager_cls, FullAttentionManager)
                self.assertIs(spec.cache_role, SparseCacheRole.INDEXER)
                self.assertEqual((spec.block_size, spec.tokens_per_state, spec.page_size_bytes),
                                 (256, 4, 8448))
                self.assertEqual(spec.block_stride_alignment.base, 256)
                self.assertEqual(spec.get_block_stride_alignment(), 1)
                self.assertEqual(spec.dtype, torch.uint8)
            if name.endswith(".tail_cache"):
                tails += 1
                self.assertIs(group.manager_cls, CircularBufferManager)
                self.assertIsInstance(spec, AttentionSpec)
                self.assertEqual((spec.block_size, spec.page_size_bytes), (16, 8384))
        self.assertEqual((indexers, tails), (12, 12))
        for tensor in plan.kv_cache_tensors:
            if tensor.host_resident:
                self.assertTrue(set(tensor.layers) <= source_names)
                self.assertEqual(tensor.block_stride, 256 * 656)
            else:
                for name in tensor.layers:
                    spec = placed[name][1]
                    self.assertGreaterEqual(tensor.block_stride, spec.page_size_bytes)
                    self.assertEqual(tensor.block_stride % spec.get_block_stride_alignment(), 0)
