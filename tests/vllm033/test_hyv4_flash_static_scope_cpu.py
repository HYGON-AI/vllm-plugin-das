# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from hcu_vllm_das.models.hy_v4_flash import flash_static as static
from hcu_vllm_das.models.hy_v4_flash.flash_static_routing import _physical_ids


def config(role, options):
    p = role == 'p'
    return NS(
        additional_config={'hy4_flash_supernode16': True, static.KEY: options},
        model_config=NS(quantization='compressed-tensors',
            hf_text_config=NS(model_type='hy_v4_flash', num_experts_per_tok=16,
                              n_routed_experts=512, num_hidden_layers=42)),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_size=1 if p else 16, prefill_context_parallel_size=16 if p else 1,
            enable_eplb=False, enable_expert_parallel=True, enable_ep_weight_filter=False,
            eplb_config=NS(num_redundant_experts=0), expert_placement_strategy='linear',
            all2all_backend='deepep_high_throughput' if p else 'deepep_low_latency'),
        kv_transfer_config=NS(kv_role='kv_producer' if p else 'kv_consumer'),
        kernel_config=NS(moe_backend='deep_gemm_mega_moe' if p else 'deep_gemm'))


def mapping(root,role):
    path = root / f'{role}.json'
    document = dict(format='hy4_flash_static_v1', role=role, model_type='hy_v4_flash',
        num_logical_experts=512, num_redundant_experts=0, ep_size=16, layer_indices=list(range(1,42)),
        physical_to_logical_map=[[(i*3+layer)%512 for i in range(512)] for layer in range(1,42)])
    path.write_text(json.dumps(document))
    return config(role, dict(role=role,expert_map_path=str(path),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())),document


class TestFlashScope(unittest.TestCase):
    def test_no_option(self):
        self.assertIsNone(static.placement_for(NS(), 1))
        self.assertFalse(static.recording_for(NS()))

    def test_route_weight_consistency(self):
        with TemporaryDirectory() as d:
            for role in 'pd':
                cfg,doc=mapping(Path(d),role)
                for i,order in enumerate(doc['physical_to_logical_map'],1):
                    slots=torch.tensor(static.placement_for(cfg,i))
                    logical=torch.arange(512).view(32,16)
                    physical=_physical_ids(logical,slots)
                    self.assertTrue(torch.equal(torch.tensor(order)[physical],logical))
                    self.assertTrue(torch.equal(_physical_ids(torch.tensor([[-1]]),slots),torch.tensor([[-1]])))
                self.assertFalse(static.recording_for(cfg))

    def test_reject(self):
        with TemporaryDirectory() as d:
            cfg,_=mapping(Path(d),'d')
            for obj,name,value in [(cfg.parallel_config,'enable_ep_weight_filter',True),
                                   (cfg.parallel_config,'enable_eplb',True),
                                   (cfg.parallel_config,'data_parallel_size',8),
                                   (cfg.model_config.hf_text_config,'n_routed_experts',256),
                                   (cfg.parallel_config.eplb_config,'num_redundant_experts',16)]:
                with patch.object(obj,name,value), self.assertRaises(ValueError):
                    static.validate_static(cfg)
            cfg.additional_config[static.KEY]['sha256']='0'*64
            with self.assertRaises(ValueError):
                static.validate_static(cfg)
            cfg.additional_config[static.KEY]={'role':'d','record_dir':d}
            self.assertTrue(static.recording_for(cfg))
            cfg.additional_config['hcu_static_eplb']={}
            with self.assertRaises(ValueError):
                static.validate_static(cfg)

    def test_histogram_and_snapshot(self):
        with TemporaryDirectory() as d:
            options=dict(record_dir=d,role='p')
            session=static._Session(options,'cpu',0)
            begin=session.counts.clone()
            ids=torch.tensor([[0,1,0,-1],[0,23,511,-1]],dtype=torch.int32)
            for i in static.LAYERS:
                static.record_counts(session.counts[i-1],ids)
            with patch.object(session,'snapshot',side_effect=[begin,session.counts.clone()]):
                session.watch()
            hist=json.loads((Path(d)/'counts/rank_00.json').read_text())['counts']
            self.assertEqual(len(hist),41)
            self.assertEqual(len(hist[0]),512)
            self.assertEqual([sum(row) for row in hist],[6]*41)
            self.assertEqual([hist[0][j] for j in [0,1,23,511]],[3,1,1,1])
            self.assertEqual(json.loads((Path(d)/'padding/rank_00.json').read_text())['slots'],[2]*41)


if __name__=='__main__':
    unittest.main()
