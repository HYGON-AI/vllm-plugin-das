"""No vLLM or GPU required. Include all layers, ranks and a negative check."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import calibration_policy as policy
import record_routes as rec
import placement_report


class TestCalibration(unittest.TestCase):
    def test_mapping(self):
        adapter=Path(__file__).resolve().parents[3]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
        with tempfile.TemporaryDirectory() as tmp, patch.object(rec,'ADAPTER',adapter):
            folder=Path(tmp)
            for side in ['p','d']:
                counts=folder/side/'counts'
                padding=folder/side/'padding'
                counts.mkdir(parents=True)
                padding.mkdir()
                for i in range(16):
                    row=[(4 if e<16 else 1) for e in range(512)]
                    name=f'rank_{i:02d}.json'
                    doc=dict(rank=i,role=side,model_type='hy_v4_flash',counts=[row]*41)
                    (counts/name).write_text(json.dumps(doc))
                    (padding/name).write_text(json.dumps(dict(rank=i,slots=[0]*41)))
                stats=rec.produce(folder/side,side)
                self.assertEqual(stats['changed_layers'],41)
                self.assertLess(stats['proposed_weighted_max_over_mean_estimate'],
                                stats['identity_weighted_max_over_mean'])
                self.assertEqual(stats['routes'],560*16*41)
                verify=rec.load('verify',adapter/'flash_static.py')
                with self.assertRaises(ValueError):
                    verify._read_map(stats['output'],stats['sha256'],'d' if side=='p' else 'p')
                for f in counts.glob('*.json'):
                    (folder/side/f.name).write_bytes(f.read_bytes())
                evidence=dict(bucket='256k',role=side,calibration_only=True,plan=stats)
                (folder/side/'evidence.json').write_text(json.dumps(evidence))
                checked=placement_report.audit(folder/side,side,'256k')
                self.assertEqual(checked['layers_changed'],41)
                self.assertEqual(checked['routed_tokens_per_layer'],560)
                self.assertAlmostEqual(checked['projected_peak_delta'],stats['estimated_peak_sum_reduction'])
                (folder/side/name).write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError,'source digest'):
                    placement_report.audit(folder/side,side,'256k')
                broken=json.loads((counts/name).read_text())
                broken['counts'][2][1]+=1
                (counts/name).write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError,'top-k'):
                    rec.produce(folder/side,side)

    def test_prior_placement_rejected(self):
        with self.assertRaisesRegex(ValueError,'topology'):
            policy.changed(dict(hcu_static_eplb={},hy4_flash_supernode16=True),'p')


if __name__=='__main__':
    unittest.main()
